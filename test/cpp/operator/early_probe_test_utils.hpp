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

#pragma once

#include "data/data_batch_utils.hpp"
#include "data/sirius_converter_registry.hpp"
#include "op/dynamic_filter/dynamic_filter_publish_plan.hpp"
#include "op/dynamic_filter/dynamic_filter_stats.hpp"
#include "op/dynamic_filter/sirius_dynamic_filter.hpp"
#include "op/early_probe_activation.hpp"
#include "op/partition/partition_sizing.hpp"
#include "op/partition_placement.hpp"
#include "op/scan/dynamic_filter_merge.hpp"
#include "op/scan/sirius_physical_dynamic_filter.hpp"
#include "op/sirius_physical_concat.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_partition.hpp"
#include "operator/dynamic_filter_replica_test_utils.hpp"
#include "operator/operator_test_utils.hpp"
#include "operator/partitioned_join_test_utils.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "utils/test_physical_operator.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/table/table.hpp>

#include <catch.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/data_repository.hpp>

#include <cstddef>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <string_view>
#include <utility>
#include <vector>

// Hand-built plans for the Early Probe Activation tests: a real hash join with its PARTITION and
// CONCAT operators, each operator the only member of its pipeline, and one GPU for Memory
// Admission. No task runs; a test that needs build data claims and deposits it through the build
// PARTITION as a task would.
namespace sirius::test::early_probe {

/// A filter operator and the Channel it reads, standing for a scan with a dynamic filter.
struct consumer {
  std::shared_ptr<sirius::op::sirius_dynamic_filter_set> channel;
  sirius::op::sirius_physical_operator* op = nullptr;
};

/// Owns the operators, pipelines and repositories of one hand-built plan.
struct plan {
  /// A pipeline of `members`, first operator first; not finished.
  std::shared_ptr<operator_utils::controllable_pipeline> pipeline(
    std::vector<op::sirius_physical_operator*> members)
  {
    auto result =
      std::make_shared<operator_utils::controllable_pipeline>(/*finished_at_start=*/false);
    for (auto* member : members) {
      build_state.add_pipeline_operator(*result, *member);
      member->set_pipeline(result);
    }
    pipelines.push_back(result);
    return result;
  }

  /// Feeds `producer`'s output into `port_id` of `target`.
  cucascade::shared_data_repository* connect(
    op::sirius_physical_operator& target,
    std::string_view port_id,
    std::shared_ptr<sirius::pipeline::sirius_pipeline> producer)
  {
    repositories.push_back(std::make_unique<cucascade::shared_data_repository>());
    auto port           = std::make_unique<op::sirius_physical_operator::port>();
    port->type          = op::MemoryBarrierType::FULL;
    port->repo          = repositories.back().get();
    port->src_pipeline  = std::move(producer);
    port->dest_pipeline = target.get_pipeline();
    target.add_port(port_id, std::move(port));
    return repositories.back().get();
  }

  /// An operator that reads no Channel.
  op::sirius_physical_operator& plain()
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
  std::shared_ptr<operator_utils::controllable_pipeline> scan(consumer const& source)
  {
    return pipeline({source.op});
  }

  /// A one-operator pipeline reading no Channel.
  std::shared_ptr<operator_utils::controllable_pipeline> scan() { return pipeline({&plain()}); }

  [[nodiscard]] std::vector<std::shared_ptr<sirius::pipeline::sirius_pipeline>> all_pipelines()
    const
  {
    return pipelines;
  }

  /// Optional. When set, `wire_join` makes the build PARTITION's pipeline with it instead of a
  /// `controllable_pipeline`, so that the pipeline closes through
  /// `sirius_pipeline::update_pipeline_status` and posts its Closure Wakes.
  std::function<std::shared_ptr<sirius::pipeline::sirius_pipeline>()> closing_pipeline_factory;

  sirius::pipeline::sirius_pipeline_build_state build_state;
  std::size_t next_operator_id = 0;
  std::vector<std::shared_ptr<sirius::pipeline::sirius_pipeline>> pipelines;
  std::vector<duckdb::unique_ptr<op::sirius_physical_operator>> owned;
  std::vector<std::unique_ptr<cucascade::shared_data_repository>> repositories;
};

/// A real hash join over PARTITION and CONCAT operators, wired into a `plan`.
struct wired_join {
  operator_utils::partitioned_join tree;
  op::sirius_physical_concat* build_concat = nullptr;
  op::sirius_physical_concat* probe_concat = nullptr;
  /// The build PARTITION's pipeline, finished by flag; null when the plan has a
  /// `closing_pipeline_factory`.
  std::shared_ptr<operator_utils::controllable_pipeline> build_layout;
  /// The build PARTITION's pipeline when the plan has a `closing_pipeline_factory`; null otherwise.
  std::shared_ptr<sirius::pipeline::sirius_pipeline> closing_build_layout;
  /// The build CONCAT's pipeline.
  std::shared_ptr<operator_utils::controllable_pipeline> build_delivery;
  /// The probe CONCAT's pipeline.
  std::shared_ptr<operator_utils::controllable_pipeline> probe_delivery;
  /// The join's own pipeline.
  std::shared_ptr<operator_utils::controllable_pipeline> output;
  /// The build CONCAT's input.
  cucascade::shared_data_repository* pending_build = nullptr;
  /// The join's build port.
  cucascade::shared_data_repository* deposited_build = nullptr;
  /// The join's probe port.
  cucascade::shared_data_repository* probe_input = nullptr;

  [[nodiscard]] op::sirius_physical_hash_join& join() const { return *tree.join; }

  /// Negotiates BUILD_PROBE for a small build, as the build PARTITION does when it sizes.
  void enter_build_probe()
  {
    auto const strategy = join().get_partition_strategy({.total_bytes          = 100 << 20,
                                                         .is_build_side        = true,
                                                         .build_foldable       = true,
                                                         .combined_total_bytes = 200 << 20,
                                                         .total_rows           = 1000,
                                                         .measured_rows        = 1000,
                                                         .resident_bytes       = 100 << 20});
    REQUIRE(strategy.build_probe);
    join().set_placement(std::make_shared<op::partition_placement const>(strategy.placement));
  }

  /// The producer the join's hint names, or null when it names none.
  [[nodiscard]] op::sirius_physical_operator* asked_producer()
  {
    auto const hint = join().get_next_task_hint();
    if (!hint) { return nullptr; }
    REQUIRE(hint->hint == op::TaskCreationHint::WAITING_FOR_INPUT_DATA);
    return hint->producer;
  }

  /// Makes the build PARTITION a plain router over the join's placement that deposits into the
  /// build CONCAT's input. Call after `enter_build_probe`.
  void route_build_through_partition()
  {
    tree.build_partition->set_input_observer(nullptr);
    tree.build_partition->set_fixed_layout({op::partition_mode::hash, join().placement()});
    tree.build_partition->add_next_port_after_sink({build_concat, "default", {}});
  }

  /// A build PARTITION task is created for `batch`: the batch leaves the PARTITION's input.
  [[nodiscard]] std::unique_ptr<op::operator_data> claim_build_input(
    std::shared_ptr<cucascade::data_batch> batch)
  {
    tree.build_partition->push_data_batch("default", std::move(batch));
    auto input = tree.build_partition->get_next_task_input_data();
    REQUIRE(input != nullptr);
    return input;
  }

  /// A build PARTITION task deposits `batch` as its whole output, in partition 0.
  void deposit_build_output(std::shared_ptr<cucascade::data_batch> batch)
  {
    tree.build_partition->sink(op::routed_operator_data{{std::move(batch)}, {0}},
                               operator_utils::default_stream());
  }

  /// A whole build PARTITION task that routes `batch` unchanged into partition 0.
  void route_build_batch(std::shared_ptr<cucascade::data_batch> batch)
  {
    auto const input = claim_build_input(batch);
    deposit_build_output(std::move(batch));
  }

  /// What the build PARTITION's last task leaves behind: the pipeline finished and, as its
  /// finalizer does, the join's session Terminal.
  void complete_build_layout()
  {
    join().dynamic_filter_session().finalize_input();
    build_layout->finished = true;
  }

  /// The build PARTITION's last task completing on `closing_build_layout`: the pipeline finalizes
  /// the PARTITION, which leaves the join's session Terminal, and then posts its Closure Wakes.
  void close_build_layout(bool original_pipeline = true)
  {
    closing_build_layout->update_pipeline_status(original_pipeline);
  }
};

/// Wires a join whose build side reads `build_source` and whose probe side reads `probe_source`.
/// With a `closing_pipeline_factory`, `build_source` is finished here: the build side has no input
/// left, so the first status update closes the build PARTITION's pipeline.
inline wired_join wire_join(plan& graph,
                            std::shared_ptr<operator_utils::controllable_pipeline> build_source,
                            std::shared_ptr<operator_utils::controllable_pipeline> probe_source,
                            operator_utils::partitioned_join_options options = {},
                            op::early_probe_mode mode = op::early_probe_mode::all_joins)
{
  wired_join wired;
  wired.tree               = operator_utils::make_partitioned_join(std::move(options));
  wired.join().early_probe = mode;
  wired.probe_concat       = &wired.join().children[0]->Cast<op::sirius_physical_concat>();
  wired.build_concat       = &wired.join().children[1]->Cast<op::sirius_physical_concat>();

  // Numbered as pipeline conversion would number them.
  for (op::sirius_physical_operator* member :
       std::initializer_list<op::sirius_physical_operator*>{&wired.join(),
                                                            wired.build_concat,
                                                            wired.probe_concat,
                                                            wired.tree.build_partition,
                                                            wired.tree.probe_partition}) {
    member->operator_id = graph.next_operator_id++;
  }

  std::shared_ptr<sirius::pipeline::sirius_pipeline> build_layout;
  if (graph.closing_pipeline_factory) {
    wired.closing_build_layout = graph.closing_pipeline_factory();
    graph.build_state.add_pipeline_operator(*wired.closing_build_layout,
                                            *wired.tree.build_partition);
    wired.tree.build_partition->set_pipeline(wired.closing_build_layout);
    graph.pipelines.push_back(wired.closing_build_layout);
    build_source->finished = true;
    // Stands for the build PARTITION's input observer.
    wired.tree.build_partition->add_finalize_listener(
      [join = &wired.join()] { join->dynamic_filter_session().finalize_input(); });
    build_layout = wired.closing_build_layout;
  } else {
    wired.build_layout = graph.pipeline({wired.tree.build_partition});
    build_layout       = wired.build_layout;
  }
  wired.build_delivery = graph.pipeline({wired.build_concat});
  auto probe_layout    = graph.pipeline({wired.tree.probe_partition});
  wired.probe_delivery = graph.pipeline({wired.probe_concat});
  wired.output         = graph.pipeline({&wired.join()});

  graph.connect(*wired.tree.build_partition, "default", std::move(build_source));
  wired.pending_build   = graph.connect(*wired.build_concat, "default", std::move(build_layout));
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
    operator_utils::initialize_memory_manager(1, {.gpu_bytes = capacity});
  cucascade::memory::memory_space* space =
    memory_manager->get_memory_space(cucascade::memory::Tier::GPU, 0);
  op::dynamic_filter_stats stats;

  /// The GPU with spilling configured to stop at `stop_threshold_bytes` of usage.
  [[nodiscard]] std::vector<op::early_probe_activation::memory_admission_space> spaces(
    std::size_t stop_threshold_bytes = std::numeric_limits<std::size_t>::max()) const
  {
    return {
      {.space = space, .capacity_bytes = capacity, .stop_threshold_bytes = stop_threshold_bytes}};
  }

  /// The GPU's usage as Memory Admission measures it.
  [[nodiscard]] std::size_t used() const { return capacity - space->get_available_memory(); }

  /// Moves `batch` to host memory, as the downgrade executor does when it spills.
  void move_to_host(cucascade::data_batch& batch) const
  {
    auto const* host =
      memory_manager->get_memory_spaces_for_tier(cucascade::memory::Tier::HOST).front();
    auto const stream = space->acquire_stream();
    {
      auto writable = batch.to_mutable();
      writable.convert_to<cucascade::host_data_representation>(
        sirius::converter_registry::get(),
        const_cast<cucascade::memory::memory_space*>(host),
        stream);
    }
    stream.sync();
  }

  /// A batch of `rows` rows in `column_count` columns of `type`, resident on the GPU.
  [[nodiscard]] std::shared_ptr<cucascade::data_batch> batch(
    cudf::size_type rows, cudf::type_id type = cudf::type_id::INT64, int column_count = 1) const
  {
    auto stream = space->acquire_stream();
    std::vector<std::unique_ptr<cudf::column>> columns;
    for (int column = 0; column < column_count; ++column) {
      columns.push_back(cudf::make_numeric_column(cudf::data_type{type},
                                                  rows,
                                                  cudf::mask_state::UNALLOCATED,
                                                  stream,
                                                  space->get_default_allocator()));
    }
    auto result = sirius::make_data_batch(
      cudf::table{std::move(columns)}, *space, stream, sirius::telemetry::batch_telemetry_info{});
    stream.sync();
    return result;
  }
};

/// A one-key Publication Plan that publishes into `channel`.
inline op::dynamic_filter_publish_plan plan_publishing_to(
  gpu_fixture& gpu, std::shared_ptr<op::sirius_dynamic_filter_set> channel)
{
  std::vector<op::dynamic_filter_publish_plan::probe_target> targets;
  targets.push_back(
    {.filter_set               = std::move(channel),
     .route_class              = op::dynamic_filter_route_class::scan,
     .accepts_zone_map_filters = true,
     .key_bindings             = {{.admitted_key_index   = 0,
                                   .channel_push_ordinal = 0,
                                   .probe_storage_type   = cudf::data_type{cudf::type_id::INT32}}}});
  return op::dynamic_filter_publish_plan{{{.planner_condition_index = 0,
                                           .build_key_ordinal       = 0,
                                           .storage_type = cudf::data_type{cudf::type_id::INT32},
                                           .key_shape    = {},
                                           .build_key_domain        = {},
                                           .build_key_proven_unique = false}},
                                         std::move(targets),
                                         replica::get_replica_spaces(*gpu.memory_manager, 1)};
}

}  // namespace sirius::test::early_probe
