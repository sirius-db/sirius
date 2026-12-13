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

#include "op/sirius_physical_operator.hpp"
#include "pipeline/repository_wiring.hpp"
#include "pipeline/sirius_pipeline.hpp"

#include <cucascade/data/data_repository.hpp>
#include <cucascade/data/data_repository_manager.hpp>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sirius {
namespace pipeline {

namespace {

//! Number @p op if it has not been numbered yet, advancing @p next_id.
void assign_if_unassigned(op::sirius_physical_operator& op, size_t& next_id)
{
  if (!op.has_operator_id()) { op.operator_id = next_id++; }
}

//! The operator that owns @p wiring's port: the destination pipeline's first operator, or its
//! sink if it has none.
op::sirius_physical_operator& destination_operator(const repository_wiring& wiring)
{
  auto& dest_pipeline = *wiring.dest_pipeline;
  return dest_pipeline.get_operators().empty() ? *dest_pipeline.get_sink().get()
                                               : dest_pipeline.get_operators()[0].get();
}

//! A producer the consumer waits for before it can start.
struct gating_producer {
  std::weak_ptr<sirius_pipeline> pipeline;
  std::int64_t priority;
};

struct spill_consumer {
  std::weak_ptr<sirius_pipeline> pipeline;
  std::vector<gating_producer> gates;
};

//! What the spill order knows about a repository created from a wiring.
struct spill_repository {
  std::size_t consumer;   //!< Index of its consumer pipeline
  std::int32_t priority;  //!< `port_residency_policy::downgrade_priority` of its port
};

//! -1 when @p consumer has created a task or all its gating producers have finished, else the
//! latest priority among the unfinished ones.
std::int64_t consumer_rank(const spill_consumer& consumer)
{
  if (auto pipeline = consumer.pipeline.lock(); pipeline && pipeline->get_tasks_created() > 0) {
    return -1;
  }
  std::int64_t rank = -1;
  for (const auto& gate : consumer.gates) {
    auto pipeline = gate.pipeline.lock();
    if (pipeline && !pipeline->is_pipeline_finished()) { rank = std::max(rank, gate.priority); }
  }
  return rank;
}

}  // namespace

size_t assign_operator_ids(const std::vector<std::shared_ptr<sirius_pipeline>>& pipelines)
{
  size_t next_id = 0;
  for (const auto& pipeline : pipelines) {
    if (!pipeline) { continue; }

    // source and sink are visited explicitly rather than relying on get_operators() to
    // contain them: a pipeline can carry a sink with an empty operators list (the
    // destination resolution below special-cases exactly that shape).
    if (auto source = pipeline->get_source()) { assign_if_unassigned(*source, next_id); }
    for (auto& op : pipeline->get_operators()) {
      assign_if_unassigned(op.get(), next_id);
    }
    if (auto sink = pipeline->get_sink()) { assign_if_unassigned(*sink, next_id); }
  }
  return next_id;
}

void materialize_repository_wiring(const std::vector<repository_wiring>& wirings,
                                   cucascade::shared_data_repository_manager& data_repo_manager)
{
  for (const auto& wiring : wirings) {
    auto* next_op      = &destination_operator(wiring);
    const size_t op_id = next_op->get_operator_id();

    data_repo_manager.add_new_repository(
      op_id, wiring.port_id, std::make_unique<::cucascade::shared_data_repository>());

    auto* repo = data_repo_manager.get_repository(op_id, wiring.port_id).get();

    auto p = std::make_unique<op::sirius_physical_operator::port>(
      wiring.barrier_type, repo, wiring.source_pipeline, wiring.dest_pipeline);
    p->residency = next_op->input_residency_policy(wiring.port_id);
    next_op->add_port(wiring.port_id, std::move(p));
    wiring.source_op->add_next_port_after_sink({next_op, wiring.port_id});
  }
}

std::function<void(std::vector<cucascade::shared_data_repository*>&)> make_spill_order(
  const std::vector<repository_wiring>& wirings,
  cucascade::shared_data_repository_manager& data_repo_manager)
{
  using repository = cucascade::shared_data_repository;

  std::vector<spill_consumer> consumers;
  std::unordered_map<const sirius_pipeline*, std::size_t> consumer_index;
  std::unordered_map<const repository*, spill_repository> known_repositories;
  for (const auto& wiring : wirings) {
    auto [it, inserted] = consumer_index.try_emplace(wiring.dest_pipeline.get(), consumers.size());
    if (inserted) { consumers.push_back({wiring.dest_pipeline, {}}); }
    auto const& dest_op = destination_operator(wiring);
    // A PIPELINE input is consumed as it arrives, and a UNION drains its arms in turn, so neither
    // waits for its producer to finish.
    auto const streams = wiring.barrier_type == op::MemoryBarrierType::PIPELINE ||
                         (wiring.barrier_type == op::MemoryBarrierType::PARTIAL &&
                          dest_op.type == op::SiriusPhysicalOperatorType::UNION);
    if (!streams) {
      consumers[it->second].gates.push_back(
        {wiring.source_pipeline,
         static_cast<std::int64_t>(wiring.source_pipeline->get_priority())});
    }
    auto const op_id = dest_op.get_operator_id();
    // The policy as materialize_repository_wiring stored it, so the operator is asked only once.
    auto const* port = dest_op.try_get_port(wiring.port_id);
    known_repositories.emplace(
      data_repo_manager.get_repository(op_id, wiring.port_id).get(),
      spill_repository{it->second, port ? port->residency.downgrade_priority : 0});
  }

  return [consumers          = std::move(consumers),
          known_repositories = std::move(known_repositories)](std::vector<repository*>& repos) {
    std::vector<std::optional<std::int64_t>> ranks(consumers.size());
    // Priority, then rank, then position: with every priority at 0 this is the rank order alone.
    std::vector<std::tuple<std::int32_t, std::int64_t, std::size_t>> keyed;
    keyed.reserve(repos.size());
    for (std::size_t i = 0; i < repos.size(); ++i) {
      std::int32_t priority = 0;
      std::int64_t rank     = -1;
      if (auto it = known_repositories.find(repos[i]); it != known_repositories.end()) {
        auto& cached = ranks[it->second.consumer];
        if (!cached) { cached = consumer_rank(consumers[it->second.consumer]); }
        priority = it->second.priority;
        rank     = *cached;
      }
      keyed.emplace_back(priority, rank, i);
    }
    std::sort(keyed.begin(), keyed.end(), std::greater<>{});
    std::vector<repository*> ordered;
    ordered.reserve(repos.size());
    for (auto const& [priority, rank, i] : keyed) {
      ordered.push_back(repos[i]);
    }
    repos = std::move(ordered);
  };
}

}  // namespace pipeline
}  // namespace sirius
