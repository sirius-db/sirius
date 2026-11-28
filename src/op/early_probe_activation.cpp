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

#include "op/early_probe_activation.hpp"

#include "log/logging.hpp"
#include "op/dynamic_filter/dynamic_filter_publisher.hpp"
#include "op/dynamic_filter/dynamic_filter_stats.hpp"
#include "op/dynamic_filter/sirius_dynamic_filter.hpp"
#include "op/dynamic_filter/sirius_physical_build_filter.hpp"
#include "op/partition_placement.hpp"
#include "op/scan/dynamic_filter_merge.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/scan/sirius_physical_dynamic_filter.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_partition.hpp"
#include "pipeline/sirius_pipeline.hpp"

#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <exception>
#include <optional>
#include <span>
#include <unordered_set>
#include <utility>
#include <variant>

namespace sirius::op {
namespace {

/// Deeper than any plan Sirius produces; a plan beyond it is not activated early.
constexpr std::size_t max_walk_depth = 256;

constexpr double bytes_per_gib = 1024.0 * 1024.0 * 1024.0;

/// The Channel @p op reads as a Consumer, or null when it reads none.
[[nodiscard]] std::shared_ptr<sirius_dynamic_filter_set const> consumed_channel(
  sirius_physical_operator const& op)
{
  std::shared_ptr<scan::dynamic_filter_consumer> consumer;
  if (op.type == SiriusPhysicalOperatorType::GPU_SCAN) {
    consumer = op.Cast<scan::sirius_gpu_scan_operator>().consumer();
  } else if (op.type == SiriusPhysicalOperatorType::DYNAMIC_FILTER) {
    consumer = op.Cast<scan::sirius_physical_dynamic_filter>().consumer();
  }
  return consumer ? consumer->channel() : nullptr;
}

/// The state of one `started_consumers` walk.
struct consumer_walk {
  std::vector<started_consumer> found;
  std::unordered_set<sirius_dynamic_filter_set const*> channels;
  std::unordered_set<sirius_physical_operator const*> visited;

  void collect(sirius_physical_operator const& op,
               std::shared_ptr<pipeline::sirius_pipeline const> const& pipeline)
  {
    auto channel = consumed_channel(op);
    if (channel && channels.insert(channel.get()).second) {
      found.push_back({std::move(channel), pipeline});
    }
  }

  /// @return false when the plan is deeper than `max_walk_depth`
  [[nodiscard]] bool visit(sirius_physical_operator const& head, std::size_t depth)
  {
    if (depth > max_walk_depth) { return false; }
    if (!visited.insert(&head).second) { return true; }
    auto const build_first_join = head.type == SiriusPhysicalOperatorType::HASH_JOIN &&
                                  head.Cast<sirius_physical_hash_join>().build_first();
    std::shared_ptr<pipeline::sirius_pipeline const> const pipeline = head.get_pipeline();
    if (build_first_join || !pipeline) {
      collect(head, pipeline);
    } else {
      // Everything in the pipeline runs as soon as its first operator has input.
      for (auto const& member : pipeline->get_operators()) {
        collect(member.get(), pipeline);
      }
    }
    for (auto const& port : head.get_ports()) {
      if (!port->src_pipeline) { continue; }
      if (build_first_join && port.get() == head.try_get_port("default")) { continue; }
      auto const producers = std::as_const(*port->src_pipeline).get_operators();
      if (producers.empty()) { continue; }
      if (!visit(producers.front().get(), depth + 1)) { return false; }
    }
    return true;
  }
};

[[nodiscard]] double to_gib(std::size_t bytes) noexcept
{
  return static_cast<double>(bytes) / bytes_per_gib;
}

}  // namespace

std::optional<std::vector<started_consumer>> started_consumers(
  sirius_physical_operator const& probe_head)
{
  consumer_walk walk;
  if (!walk.visit(probe_head, 0)) { return std::nullopt; }
  return std::move(walk.found);
}

void early_probe_activation::bind(wiring value) noexcept
{
  _wiring  = std::move(value);
  _state   = state::armed;
  _verdict = activation_verdict::build_layout_pending;
}

bool early_probe_activation::claim(partition_placement const* placement) noexcept
{
  if (_state != state::armed) { return false; }
  ++_measured.evaluations;
  try {
    _verdict = evaluate(placement);
  } catch (...) {
    log::log_noexcept([&] {
      try {
        throw;
      } catch (std::exception const& error) {
        SIRIUS_LOG_ERROR("[early_probe] join {}: evaluation failed, not activated early: {}",
                         _wiring.join_id,
                         error.what());
      } catch (...) {
        SIRIUS_LOG_ERROR("[early_probe] join {}: evaluation failed, not activated early",
                         _wiring.join_id);
      }
    });
    leave_armed(state::closed);
    return false;
  }
  if (_verdict == activation_verdict::open) {
    leave_armed(state::activated);
    return true;
  }
  // The demand does not change any more and was measured against this moment's usage; measuring
  // again on every later request would only wait for other work to release memory.
  if (_verdict == activation_verdict::memory_refused) { leave_armed(state::closed); }
  return false;
}

void early_probe_activation::close() noexcept
{
  if (_state == state::armed) { leave_armed(state::closed); }
}

activation_verdict early_probe_activation::evaluate(partition_placement const* placement)
{
  // A pipeline also finishes when its query fails, with build rows that were never routed.
  auto const routed = _wiring.build_layout->is_pipeline_finished()
                        ? std::optional{_wiring.build_partition->routing()}
                        : std::nullopt;
  activation_inputs inputs{
    .eligible              = true,
    .build_layout_complete = routed && routed->input_routed(),
    .session_terminal      = _wiring.session->terminal(),
    .pending_channels      = static_cast<std::size_t>(std::ranges::count_if(
      _wiring.started,
      [](started_consumer const& consumer) {
        return !consumer.channel->terminal() &&
               !(consumer.pipeline && consumer.pipeline->is_pipeline_finished());
      })),
    .memory_admitted       = true};
  _measured.pending_channels = inputs.pending_channels;
  if (decide_activation(inputs) == activation_verdict::open) {
    std::vector<std::size_t> partition_demand(routed->destinations.size());
    std::ranges::transform(
      routed->destinations, partition_demand.begin(), [](auto const& destination) {
        return build_partition_demand(destination.bytes, destination.rows);
      });
    inputs.memory_admitted = memory_admitted(placement, partition_demand);
  }
  return decide_activation(inputs);
}

bool early_probe_activation::memory_admitted(partition_placement const* placement,
                                             std::span<std::size_t const> partition_demand)
{
  auto const gpu_count = _wiring.spaces.size();
  std::vector<int> gpu_ids(gpu_count);
  std::vector<gpu_headroom> headroom(gpu_count);
  std::vector<std::size_t> demand(gpu_count, 0);
  for (std::size_t index = 0; index < gpu_count; ++index) {
    auto const& gpu = _wiring.spaces[index];
    // Usage is measured from the capacity, as the space's own spill thresholds are.
    auto const available = gpu.space->get_available_memory();
    gpu_ids[index]       = gpu.space->get_device_id();
    headroom[index]      = {
           .used_bytes           = available >= gpu.capacity_bytes ? 0 : gpu.capacity_bytes - available,
           .stop_threshold_bytes = gpu.stop_threshold_bytes};
  }
  for (std::size_t partition = 0; partition < partition_demand.size(); ++partition) {
    auto const placed_on = placement != nullptr && partition < placement->num_partitions()
                             ? placement->device_for(partition)
                             : std::nullopt;
    charge_build_partition(demand, gpu_ids, placed_on, partition_demand[partition]);
  }
  if (auto const decider = deciding_gpu(headroom, demand)) {
    _measured.decider = deciding_reading{.gpu_id       = gpu_ids[*decider],
                                         .demand_bytes = demand[*decider],
                                         .headroom     = headroom[*decider]};
  }
  // Without a GPU to measure, Memory Admission cannot be shown.
  return gpu_count != 0 && admits_build_progress(headroom, demand);
}

void early_probe_activation::leave_armed(state next) noexcept
{
  _state = next;
  if (_wiring.stats != nullptr) {
    auto& counter = next == state::activated ? _wiring.stats->early_probe_activations
                                             : _wiring.stats->early_probe_activations_closed;
    counter.fetch_add(1, std::memory_order_relaxed);
  }
  log::log_noexcept([&] {
    // The Memory Admission rule on the GPU that decided it: admitted iff demand <= headroom.
    // gpu=-1 when Memory Admission was never read or the query has no GPU to measure.
    auto const reading = _measured.decider.value_or(deciding_reading{});
    SIRIUS_LOG_INFO(
      "[early_probe] join {} {} verdict={} evaluations={} filter_plan={} "
      "started_consumers={} pending_channels={} gpu={} demand_gib={:.3f} "
      "headroom_gib={:.3f}",
      _wiring.join_id,
      next == state::activated ? "activated" : "closed",
      to_string(_verdict),
      _measured.evaluations,
      _wiring.has_filter_plan,
      _wiring.started.size(),
      _measured.pending_channels,
      reading.gpu_id,
      to_gib(reading.demand_bytes),
      to_gib(reading.headroom.stop_threshold_bytes) - to_gib(reading.headroom.used_bytes));
  });
}

std::vector<early_probe_activation::memory_admission_space> memory_admission_spaces(
  std::span<cucascade::memory::memory_space const* const> gpu_spaces,
  std::span<cucascade::memory::memory_space_config const> configs,
  std::span<int const> active_gpu_ids)
{
  std::vector<early_probe_activation::memory_admission_space> spaces;
  spaces.reserve(active_gpu_ids.size());
  for (auto const gpu_id : active_gpu_ids) {
    auto const space = std::ranges::find_if(gpu_spaces, [&](auto const* candidate) {
      return candidate != nullptr && candidate->get_device_id() == gpu_id;
    });
    cucascade::memory::gpu_memory_space_config const* config = nullptr;
    for (auto const& configured : configs) {
      auto const* gpu = std::get_if<cucascade::memory::gpu_memory_space_config>(&configured);
      if (gpu != nullptr && gpu->device_id == gpu_id) {
        config = gpu;
        break;
      }
    }
    if (space == gpu_spaces.end() || config == nullptr) {
      SIRIUS_LOG_WARN(
        "[early_probe] GPU {} has no {}: Memory Admission cannot be shown, no join of this query "
        "is activated early",
        gpu_id,
        space == gpu_spaces.end() ? "memory space" : "memory space configuration");
      return {};
    }
    spaces.push_back({.space                = *space,
                      .capacity_bytes       = config->memory_capacity,
                      .stop_threshold_bytes = config->downgrade_stop_threshold()});
  }
  return spaces;
}

void wire_early_probe_activation(
  std::span<std::shared_ptr<pipeline::sirius_pipeline> const> pipelines,
  std::span<early_probe_activation::memory_admission_space const> spaces,
  dynamic_filter_stats* stats)
{
  // A Construction Site: finalizing `site` leaves `session` Terminal.
  struct construction_site {
    dynamic_filter_publication_session const* session;
    sirius_physical_operator* site;
  };
  std::vector<sirius_physical_hash_join*> joins;
  std::vector<construction_site> sites;
  std::unordered_set<sirius_physical_operator const*> seen;
  for (auto const& pipeline : pipelines) {
    if (!pipeline) { continue; }
    for (auto const& member : pipeline->get_operators()) {
      auto& op = member.get();
      if (!seen.insert(&op).second) { continue; }
      if (op.type == SiriusPhysicalOperatorType::HASH_JOIN) {
        auto& join = op.Cast<sirius_physical_hash_join>();
        joins.push_back(&join);
        if (auto* build = join.build_partition()) {
          sites.push_back({&join.dynamic_filter_session(), build});
        }
      } else if (op.type == SiriusPhysicalOperatorType::BUILD_FILTER) {
        auto& stage = op.Cast<sirius_physical_build_filter>();
        sites.push_back({&stage.session(), &stage});
      }
    }
  }

  for (auto* join : joins) {
    if (!join->bind_early_probe(spaces, stats)) { continue; }
    join->build_partition()->request_on_pipeline_close(*join);
    // A Started Consumer's Channel becomes Terminal when its last Producer does, which is no
    // later than the pipeline of that Producer's Construction Site finishing.
    auto const started = join->early_probe_state().started();
    for (auto* producer : joins) {
      if (producer == join) { continue; }
      auto const& session = producer->dynamic_filter_session();
      auto const publishes_to_started =
        std::ranges::any_of(session.plan().probe_targets(), [&](auto const& target) {
          return std::ranges::any_of(started, [&](started_consumer const& consumer) {
            return consumer.channel.get() == target.filter_set.get();
          });
        });
      if (!publishes_to_started) { continue; }
      for (auto const& site : sites) {
        if (site.session == &session) { site.site->request_on_pipeline_close(*join); }
      }
    }
  }
}

}  // namespace sirius::op
