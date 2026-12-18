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

#include "utils/test_physical_operator.hpp"

#include <catch.hpp>
#include <cucascade/data/data_repository_manager.hpp>
#include <op/sirius_physical_operator.hpp>
#include <pipeline/repository_wiring.hpp>
#include <pipeline/sirius_pipeline.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <string_view>
#include <vector>

using sirius::op::MemoryBarrierType;
using sirius::op::port_residency_policy;
using sirius::op::sirius_physical_operator;
using sirius::pipeline::materialize_repository_wiring;
using sirius::pipeline::repository_wiring;
using sirius::pipeline::sirius_pipeline;
using sirius::pipeline::sirius_pipeline_build_state;

namespace {

// Test scaffolding: minimal pipeline_build_context, reused across cases.
class wiring_test_env {
 public:
  wiring_test_env() = default;

  std::shared_ptr<sirius_pipeline> make_pipeline()
  {
    auto pipeline = std::make_shared<sirius_pipeline>(build_ctx);
    pipelines.push_back(pipeline);
    return pipeline;
  }

  // Number every operator built so far, exactly as sirius_engine does between pipeline
  // conversion and repository wiring. materialize_repository_wiring reads operator ids,
  // so this must run first.
  void assign_ids() { sirius::pipeline::assign_operator_ids(pipelines); }

  sirius::pipeline::pipeline_build_context build_ctx{nullptr};
  std::vector<std::shared_ptr<sirius_pipeline>> pipelines;
};

// Build a pipeline with the given sink and operator list. `operators` may be
// empty to test the "next_op = sink" code path.
std::shared_ptr<sirius_pipeline> build_pipeline(
  wiring_test_env& env,
  sirius_physical_operator* sink,
  const std::vector<sirius_physical_operator*>& operators,
  size_t pipeline_id)
{
  auto pipeline = env.make_pipeline();
  sirius_pipeline_build_state build_state;
  build_state.set_pipeline_sink(*pipeline, sink, /*pipeline_idx=*/0);
  for (auto* op : operators) {
    build_state.add_pipeline_operator(*pipeline, *op);
  }
  pipeline->set_pipeline_id(pipeline_id);
  return pipeline;
}

// Answers input_residency_policy from `policies`, by port id: at first only its "build" port
// leaves its input in place and asks to be spilled first. Records each port id it is asked about.
class residency_test_operator : public sirius::op::test_physical_operator {
 public:
  using sirius::op::test_physical_operator::test_physical_operator;

  static constexpr port_residency_policy build_policy{.materialize_inputs_on_gpu = false,
                                                      .downgrade_priority        = 100};

  port_residency_policy input_residency_policy(std::string_view port_id) const override
  {
    queried_port_ids.emplace_back(port_id);
    auto const it = policies.find(port_id);
    return it == policies.end() ? port_residency_policy{} : it->second;
  }

  std::map<std::string, port_residency_policy, std::less<>> policies{{"build", build_policy}};
  mutable std::vector<std::string> queried_port_ids;
};

}  // namespace

TEST_CASE("materialize: basic 4-arg-style wiring attaches port and records sink fanout",
          "[repository_wiring][materializer]")
{
  wiring_test_env env;
  cucascade::shared_data_repository_manager mgr;

  // Source pipeline: sink op pushes through "default" port at FULL barrier.
  sirius::op::test_physical_operator source_sink;
  auto src_pipeline = build_pipeline(env, &source_sink, /*operators=*/{}, /*pipeline_id=*/0);

  // Destination pipeline: first non-sink operator is the consumer.
  sirius::op::test_physical_operator dest_first_op;
  sirius::op::test_physical_operator dest_sink;
  auto dest_pipeline = build_pipeline(env, &dest_sink, {&dest_first_op}, /*pipeline_id=*/1);

  std::vector<repository_wiring> wirings = {{std::string_view{"default"},
                                             MemoryBarrierType::FULL,
                                             &source_sink,
                                             src_pipeline,
                                             dest_pipeline}};

  env.assign_ids();

  materialize_repository_wiring(wirings, mgr);

  // Port should land on dest_first_op (operators[0]), not on dest_sink.
  auto* port = dest_first_op.get_port("default");
  REQUIRE(port != nullptr);
  CHECK(port->type == MemoryBarrierType::FULL);
  CHECK(port->repo != nullptr);
  CHECK(port->src_pipeline == src_pipeline);
  CHECK(port->dest_pipeline == dest_pipeline);

  // Sink fanout records the same (next_op, port_id) pair.
  auto next_ports = source_sink.get_next_ports_after_sink();
  REQUIRE(next_ports.size() == 1);
  CHECK(next_ports[0].next_operator == &dest_first_op);
  CHECK(next_ports[0].next_operator_port_name == "default");

  // Repository was registered under the destination operator's id.
  CHECK(mgr.get_repository(dest_first_op.operator_id, "default").get() == port->repo);
}

TEST_CASE("materialize: empty operators routes port onto destination sink",
          "[repository_wiring][materializer]")
{
  wiring_test_env env;
  cucascade::shared_data_repository_manager mgr;

  sirius::op::test_physical_operator source_sink;
  auto src_pipeline = build_pipeline(env, &source_sink, {}, /*pipeline_id=*/0);

  // Destination pipeline has no intermediate operators; port should go on the sink.
  sirius::op::test_physical_operator dest_sink;
  auto dest_pipeline = build_pipeline(env, &dest_sink, /*operators=*/{}, /*pipeline_id=*/1);

  std::vector<repository_wiring> wirings = {{std::string_view{"scan"},
                                             MemoryBarrierType::PIPELINE,
                                             &source_sink,
                                             src_pipeline,
                                             dest_pipeline}};

  env.assign_ids();

  materialize_repository_wiring(wirings, mgr);

  auto* port = dest_sink.get_port("scan");
  REQUIRE(port != nullptr);
  CHECK(port->type == MemoryBarrierType::PIPELINE);
  CHECK(port->repo != nullptr);

  auto next_ports = source_sink.get_next_ports_after_sink();
  REQUIRE(next_ports.size() == 1);
  CHECK(next_ports[0].next_operator == &dest_sink);
}

TEST_CASE("materialize: explicit source op (5-arg-style) records fanout on the sub-operator",
          "[repository_wiring][materializer]")
{
  wiring_test_env env;
  cucascade::shared_data_repository_manager mgr;

  // The descriptor names a source_op other than the pipeline's sink, so
  // add_next_port_after_sink should land on it instead of on the sink.
  sirius::op::test_physical_operator pipeline_sink;
  sirius::op::test_physical_operator sub_emitter;
  auto src_pipeline = build_pipeline(env, &pipeline_sink, {}, /*pipeline_id=*/0);

  sirius::op::test_physical_operator dest_first_op;
  sirius::op::test_physical_operator dest_sink;
  auto dest_pipeline = build_pipeline(env, &dest_sink, {&dest_first_op}, /*pipeline_id=*/1);

  std::vector<repository_wiring> wirings = {{std::string_view{"default"},
                                             MemoryBarrierType::FULL,
                                             &sub_emitter,  // explicit source op
                                             src_pipeline,
                                             dest_pipeline}};

  env.assign_ids();

  materialize_repository_wiring(wirings, mgr);

  // Sub-emitter records the fanout, NOT pipeline_sink.
  auto sub_ports = sub_emitter.get_next_ports_after_sink();
  REQUIRE(sub_ports.size() == 1);
  CHECK(sub_ports[0].next_operator == &dest_first_op);

  auto sink_ports = pipeline_sink.get_next_ports_after_sink();
  CHECK(sink_ports.size() == 0);
}

TEST_CASE("materialize: multiple wirings to the same destination attach distinct ports",
          "[repository_wiring][materializer][residency_policy]")
{
  wiring_test_env env;
  cucascade::shared_data_repository_manager mgr;

  sirius::op::test_physical_operator probe_sink;
  auto probe_pipeline = build_pipeline(env, &probe_sink, {}, /*pipeline_id=*/0);

  sirius::op::test_physical_operator build_sink;
  auto build_pipeline_handle = build_pipeline(env, &build_sink, {}, /*pipeline_id=*/1);

  // Hash-join-like destination: receives "default" from probe and "build" from build side.
  sirius::op::test_physical_operator hash_join_op;
  sirius::op::test_physical_operator dest_sink;
  auto dest_pipeline = build_pipeline(env, &dest_sink, {&hash_join_op}, /*pipeline_id=*/2);

  std::vector<repository_wiring> wirings = {
    {std::string_view{"default"},
     MemoryBarrierType::PARTIAL,
     &probe_sink,
     probe_pipeline,
     dest_pipeline},
    {std::string_view{"build"},
     MemoryBarrierType::FULL,
     &build_sink,
     build_pipeline_handle,
     dest_pipeline},
  };

  env.assign_ids();

  materialize_repository_wiring(wirings, mgr);

  auto* default_port = hash_join_op.get_port("default");
  auto* build_port   = hash_join_op.get_port("build");
  REQUIRE(default_port != nullptr);
  REQUIRE(build_port != nullptr);
  CHECK(default_port->type == MemoryBarrierType::PARTIAL);
  CHECK(build_port->type == MemoryBarrierType::FULL);
  CHECK(default_port->src_pipeline == probe_pipeline);
  CHECK(build_port->src_pipeline == build_pipeline_handle);
  CHECK(default_port->repo != build_port->repo);  // Each port has its own repo.

  // An operator that does not override input_residency_policy wires with the default policy.
  for (auto* port : {default_port, build_port}) {
    CHECK(port->residency == port_residency_policy{});
  }
}

TEST_CASE("materialize: opted-in port gets the operator's residency policy",
          "[repository_wiring][materializer][residency_policy]")
{
  wiring_test_env env;
  cucascade::shared_data_repository_manager mgr;

  sirius::op::test_physical_operator probe_sink;
  auto probe_pipeline = build_pipeline(env, &probe_sink, {}, /*pipeline_id=*/0);

  sirius::op::test_physical_operator build_sink;
  auto build_pipeline_handle = build_pipeline(env, &build_sink, {}, /*pipeline_id=*/1);

  residency_test_operator join_op;
  sirius::op::test_physical_operator dest_sink;
  auto dest_pipeline = build_pipeline(env, &dest_sink, {&join_op}, /*pipeline_id=*/2);

  std::vector<repository_wiring> wirings = {
    {std::string_view{"default"},
     MemoryBarrierType::PARTIAL,
     &probe_sink,
     probe_pipeline,
     dest_pipeline},
    {std::string_view{"build"},
     MemoryBarrierType::FULL,
     &build_sink,
     build_pipeline_handle,
     dest_pipeline},
  };

  env.assign_ids();

  materialize_repository_wiring(wirings, mgr);

  auto* default_port = join_op.get_port("default");
  auto* build_port   = join_op.get_port("build");
  REQUIRE(default_port != nullptr);
  REQUIRE(build_port != nullptr);

  CHECK(build_port->residency == residency_test_operator::build_policy);
  CHECK(default_port->residency == port_residency_policy{});

  // Both ports feed one consumer, so they tie on rank and the tie would put "default" first.
  // The build port's priority puts its repository first instead.
  auto order = sirius::pipeline::make_spill_order(wirings, mgr);
  auto repos = mgr.get_repositories();
  order(repos);
  CHECK(repos ==
        std::vector<cucascade::shared_data_repository*>{build_port->repo, default_port->repo});

  // The policy is read once per port, with the wiring's exact port id; the spill order reads the
  // port's copy.
  CHECK(join_op.queried_port_ids == std::vector<std::string>{"default", "build"});
}

TEST_CASE("materialize: empty operators applies the destination sink's residency policy",
          "[repository_wiring][materializer][residency_policy]")
{
  wiring_test_env env;
  cucascade::shared_data_repository_manager mgr;

  sirius::op::test_physical_operator source_sink;
  auto src_pipeline = build_pipeline(env, &source_sink, {}, /*pipeline_id=*/0);

  // No intermediate operators: the sink is the destination, so its policy applies.
  residency_test_operator dest_sink;
  auto dest_pipeline = build_pipeline(env, &dest_sink, /*operators=*/{}, /*pipeline_id=*/1);

  std::vector<repository_wiring> wirings = {{std::string_view{"build"},
                                             MemoryBarrierType::FULL,
                                             &source_sink,
                                             src_pipeline,
                                             dest_pipeline}};

  env.assign_ids();

  materialize_repository_wiring(wirings, mgr);

  auto* port = dest_sink.get_port("build");
  REQUIRE(port != nullptr);
  CHECK(port->residency == residency_test_operator::build_policy);
  CHECK(dest_sink.queried_port_ids == std::vector<std::string>{"build"});
}

namespace {

class finishable_pipeline : public sirius_pipeline {
 public:
  using sirius_pipeline::sirius_pipeline;
  bool is_pipeline_finished() const override { return finished; }
  bool finished = false;
};

}  // namespace

TEST_CASE("spill order puts the repositories whose consumer runs latest first",
          "[repository_wiring][materializer]")
{
  wiring_test_env env;
  cucascade::shared_data_repository_manager mgr;
  std::vector<std::shared_ptr<finishable_pipeline>> p;
  std::vector<sirius::op::test_physical_operator> sinks(5);
  sirius::op::test_physical_operator partition_op;
  sirius::op::test_physical_operator join_op;
  // Scheduler priorities, lower runs first: the probe producer runs before the build producer.
  std::vector<sirius::exec::queue_priority> const priorities = {0, 1, 3, 2, 4};
  for (size_t i = 0; i < sinks.size(); ++i) {
    auto pipeline = std::make_shared<finishable_pipeline>(env.build_ctx);
    sirius_pipeline_build_state build_state;
    build_state.set_pipeline_sink(*pipeline, &sinks[i], /*pipeline_idx=*/0);
    if (i == 1) { build_state.add_pipeline_operator(*pipeline, partition_op); }
    if (i == 4) { build_state.add_pipeline_operator(*pipeline, join_op); }
    pipeline->set_pipeline_id(i);
    pipeline->set_priority(priorities[i]);
    p.push_back(pipeline);
    env.pipelines.push_back(pipeline);
  }
  // 0 scan -> 1 partition (FULL); 2 build (FULL) and 3 probe (PARTIAL) producers -> 4 join.
  std::vector<repository_wiring> wirings = {
    {std::string_view{"default"}, MemoryBarrierType::FULL, &sinks[0], p[0], p[1]},
    {std::string_view{"build"}, MemoryBarrierType::FULL, &sinks[2], p[2], p[4]},
    {std::string_view{"default"}, MemoryBarrierType::PARTIAL, &sinks[3], p[3], p[4]},
  };
  env.assign_ids();
  materialize_repository_wiring(wirings, mgr);
  auto order = sirius::pipeline::make_spill_order(wirings, mgr);

  auto* partition_input = partition_op.get_port("default")->repo;
  auto* join_build      = join_op.get_port("build")->repo;
  auto* join_probe      = join_op.get_port("default")->repo;
  cucascade::shared_data_repository unknown;
  auto sweep = [&] {
    auto repos = mgr.get_repositories();
    repos.push_back(&unknown);
    order(repos);
    return repos;
  };
  using order_t = std::vector<cucascade::shared_data_repository*>;

  // The join waits for the build producer (priority 3); its probe input waits with it.
  CHECK(sweep() == order_t{join_probe, join_build, partition_input, &unknown});

  // Once the join has created a task, its inputs are in use.
  p[4]->mark_task_created();
  CHECK(sweep() == order_t{partition_input, &unknown, join_probe, join_build});
}

TEST_CASE("spill order gates a consumer on every producer until it creates a task",
          "[repository_wiring][materializer]")
{
  wiring_test_env env;
  cucascade::shared_data_repository_manager mgr;
  std::vector<std::shared_ptr<finishable_pipeline>> p;
  std::vector<sirius::op::test_physical_operator> sinks(9);
  // Consumer operators of pipelines 2..6 and 8.
  std::vector<sirius::op::test_physical_operator> ops(7);
  std::vector<sirius::exec::queue_priority> const priorities = {0, 1, 2, 5, 3, 6, 7, 4, 8};
  for (size_t i = 0; i < sinks.size(); ++i) {
    auto pipeline = std::make_shared<finishable_pipeline>(env.build_ctx);
    sirius_pipeline_build_state build_state;
    build_state.set_pipeline_sink(*pipeline, &sinks[i], /*pipeline_idx=*/0);
    if (i >= 2 && i != 7) { build_state.add_pipeline_operator(*pipeline, ops[i - 2]); }
    pipeline->set_pipeline_id(i);
    pipeline->set_priority(priorities[i]);
    p.push_back(pipeline);
    env.pipelines.push_back(pipeline);
  }
  // The planner's join wrapping: 0 build scan -> 2 build partition (FULL); 1 probe scan -> 3 probe
  // partition (PARTIAL); partitions -> 4 build and 5 probe concat (PARTIAL); concats -> 6 join
  // (PARTIAL). An unrelated 7 producer -> 8 consumer (FULL) ranks between the two concats.
  std::vector<repository_wiring> wirings = {
    {std::string_view{"default"}, MemoryBarrierType::FULL, &sinks[0], p[0], p[2]},
    {std::string_view{"default"}, MemoryBarrierType::PARTIAL, &sinks[1], p[1], p[3]},
    {std::string_view{"default"}, MemoryBarrierType::PARTIAL, &sinks[2], p[2], p[4]},
    {std::string_view{"default"}, MemoryBarrierType::PARTIAL, &sinks[3], p[3], p[5]},
    {std::string_view{"build"}, MemoryBarrierType::PARTIAL, &sinks[4], p[4], p[6]},
    {std::string_view{"default"}, MemoryBarrierType::PARTIAL, &sinks[5], p[5], p[6]},
    {std::string_view{"default"}, MemoryBarrierType::FULL, &sinks[7], p[7], p[8]},
  };
  env.assign_ids();
  materialize_repository_wiring(wirings, mgr);
  auto order = sirius::pipeline::make_spill_order(wirings, mgr);

  auto* build_partition = ops[0].get_port("default")->repo;
  auto* probe_partition = ops[1].get_port("default")->repo;
  auto* build_concat    = ops[2].get_port("default")->repo;
  auto* probe_concat    = ops[3].get_port("default")->repo;
  auto* join_build      = ops[4].get_port("build")->repo;
  auto* join_probe      = ops[4].get_port("default")->repo;
  auto* other           = ops[6].get_port("default")->repo;
  auto sweep            = [&] {
    auto repos = mgr.get_repositories();
    order(repos);
    return repos;
  };
  using order_t = std::vector<cucascade::shared_data_repository*>;

  // Each consumer ranks by the latest producer it waits for, whatever its ports' barriers.
  CHECK(
    sweep() ==
    order_t{
      join_probe, join_build, probe_concat, other, build_concat, probe_partition, build_partition});

  // Partitions with a task consume their inputs; the concats and the join still wait.
  p[0]->finished = true;
  p[1]->finished = true;
  p[2]->mark_task_created();
  p[3]->mark_task_created();
  CHECK(
    sweep() ==
    order_t{
      join_probe, join_build, probe_concat, other, build_concat, probe_partition, build_partition});

  // Once the probe side is done, the join waits only for the build concat.
  p[3]->finished = true;
  p[5]->mark_task_created();
  p[5]->finished = true;
  CHECK(
    sweep() ==
    order_t{
      other, join_probe, join_build, build_concat, probe_concat, probe_partition, build_partition});

  // Once the join has created a task, its inputs are in use.
  p[6]->mark_task_created();
  CHECK(
    sweep() ==
    order_t{
      other, build_concat, join_probe, join_build, probe_concat, probe_partition, build_partition});

  // Ties go in descending (operator id, port).
  for (auto& pipeline : p) {
    pipeline->finished = true;
  }
  CHECK(
    sweep() ==
    order_t{
      other, join_probe, join_build, probe_concat, build_concat, probe_partition, build_partition});
}

namespace {

// Downgrade priorities for the three ports of the plan in spill_order_names().
struct port_priorities {
  std::int32_t partition_input = 0;
  std::int32_t join_build      = 0;
  std::int32_t join_probe      = 0;
};

// The spill order of the plan in "spill order puts the repositories whose consumer runs latest
// first", by port name, with @p priorities set on its ports. "unknown" is a repository the
// wirings did not create.
std::vector<std::string> spill_order_names(port_priorities priorities, bool join_has_task)
{
  wiring_test_env env;
  cucascade::shared_data_repository_manager mgr;
  std::vector<std::shared_ptr<finishable_pipeline>> p;
  std::vector<sirius::op::test_physical_operator> sinks(5);
  residency_test_operator partition_op;
  residency_test_operator join_op;
  partition_op.policies = {{"default", {.downgrade_priority = priorities.partition_input}}};
  join_op.policies      = {{"build", {.downgrade_priority = priorities.join_build}},
                           {"default", {.downgrade_priority = priorities.join_probe}}};
  std::vector<sirius::exec::queue_priority> const scheduler_priorities = {0, 1, 3, 2, 4};
  for (size_t i = 0; i < sinks.size(); ++i) {
    auto pipeline = std::make_shared<finishable_pipeline>(env.build_ctx);
    sirius_pipeline_build_state build_state;
    build_state.set_pipeline_sink(*pipeline, &sinks[i], /*pipeline_idx=*/0);
    if (i == 1) { build_state.add_pipeline_operator(*pipeline, partition_op); }
    if (i == 4) { build_state.add_pipeline_operator(*pipeline, join_op); }
    pipeline->set_pipeline_id(i);
    pipeline->set_priority(scheduler_priorities[i]);
    p.push_back(pipeline);
    env.pipelines.push_back(pipeline);
  }
  std::vector<repository_wiring> wirings = {
    {std::string_view{"default"}, MemoryBarrierType::FULL, &sinks[0], p[0], p[1]},
    {std::string_view{"build"}, MemoryBarrierType::FULL, &sinks[2], p[2], p[4]},
    {std::string_view{"default"}, MemoryBarrierType::PARTIAL, &sinks[3], p[3], p[4]},
  };
  env.assign_ids();
  materialize_repository_wiring(wirings, mgr);
  auto order = sirius::pipeline::make_spill_order(wirings, mgr);
  if (join_has_task) { p[4]->mark_task_created(); }

  cucascade::shared_data_repository unknown;
  std::map<const cucascade::shared_data_repository*, std::string> const names = {
    {partition_op.get_port("default")->repo, "partition_input"},
    {join_op.get_port("build")->repo, "join_build"},
    {join_op.get_port("default")->repo, "join_probe"},
    {&unknown, "unknown"},
  };
  auto repos = mgr.get_repositories();
  repos.push_back(&unknown);
  order(repos);
  std::vector<std::string> ordered;
  for (auto const* repo : repos) {
    ordered.push_back(names.at(repo));
  }
  return ordered;
}

}  // namespace

TEST_CASE("spill order puts a higher downgrade priority before the rank",
          "[repository_wiring][materializer][residency_policy]")
{
  using names = std::vector<std::string>;

  SECTION("every priority at 0 leaves the rank order as it is")
  {
    // The orders of "spill order puts the repositories whose consumer runs latest first".
    CHECK(spill_order_names({}, /*join_has_task=*/false) ==
          names{"join_probe", "join_build", "partition_input", "unknown"});
    CHECK(spill_order_names({}, /*join_has_task=*/true) ==
          names{"partition_input", "unknown", "join_probe", "join_build"});
  }
  SECTION("a higher priority goes first, whatever its rank")
  {
    CHECK(spill_order_names({.partition_input = 100}, /*join_has_task=*/false) ==
          names{"partition_input", "join_probe", "join_build", "unknown"});
    CHECK(spill_order_names({.partition_input = 100}, /*join_has_task=*/true) ==
          names{"partition_input", "unknown", "join_probe", "join_build"});
  }
  SECTION("a negative priority goes after the repositories without one")
  {
    CHECK(spill_order_names({.join_build = -5}, /*join_has_task=*/false) ==
          names{"join_probe", "partition_input", "unknown", "join_build"});
  }
  SECTION("the rank orders repositories of equal priority")
  {
    CHECK(spill_order_names({.partition_input = 7, .join_build = 7}, /*join_has_task=*/false) ==
          names{"join_build", "partition_input", "join_probe", "unknown"});
  }
}

TEST_CASE("spill order does not gate streaming inputs or UNION arms",
          "[repository_wiring][materializer]")
{
  wiring_test_env env;
  cucascade::shared_data_repository_manager mgr;
  std::vector<std::shared_ptr<finishable_pipeline>> p;
  std::vector<sirius::op::test_physical_operator> sinks(7);
  sirius::op::test_physical_operator other_op;
  sirius::op::test_physical_operator union_op;
  sirius::op::test_physical_operator stream_op;
  union_op.type = sirius::op::SiriusPhysicalOperatorType::UNION;
  std::vector<sirius::exec::queue_priority> const priorities = {0, 3, 1, 2, 4, 5, 6};
  for (size_t i = 0; i < sinks.size(); ++i) {
    auto pipeline = std::make_shared<finishable_pipeline>(env.build_ctx);
    sirius_pipeline_build_state build_state;
    build_state.set_pipeline_sink(*pipeline, &sinks[i], /*pipeline_idx=*/0);
    if (i == 3) { build_state.add_pipeline_operator(*pipeline, other_op); }
    if (i == 4) { build_state.add_pipeline_operator(*pipeline, union_op); }
    if (i == 6) { build_state.add_pipeline_operator(*pipeline, stream_op); }
    pipeline->set_pipeline_id(i);
    pipeline->set_priority(priorities[i]);
    p.push_back(pipeline);
    env.pipelines.push_back(pipeline);
  }
  // 0 and 1 arms -> 4 union (PARTIAL); 2 producer -> 3 consumer (FULL); 5 -> 6 (PIPELINE).
  std::vector<repository_wiring> wirings = {
    {std::string_view{"union_0"}, MemoryBarrierType::PARTIAL, &sinks[0], p[0], p[4]},
    {std::string_view{"union_1"}, MemoryBarrierType::PARTIAL, &sinks[1], p[1], p[4]},
    {std::string_view{"default"}, MemoryBarrierType::FULL, &sinks[2], p[2], p[3]},
    {std::string_view{"default"}, MemoryBarrierType::PIPELINE, &sinks[5], p[5], p[6]},
  };
  env.assign_ids();
  materialize_repository_wiring(wirings, mgr);
  auto order = sirius::pipeline::make_spill_order(wirings, mgr);

  auto* arm_0  = union_op.get_port("union_0")->repo;
  auto* arm_1  = union_op.get_port("union_1")->repo;
  auto* other  = other_op.get_port("default")->repo;
  auto* stream = stream_op.get_port("default")->repo;
  auto repos   = mgr.get_repositories();
  order(repos);
  CHECK(repos == std::vector<cucascade::shared_data_repository*>{other, stream, arm_1, arm_0});
}
