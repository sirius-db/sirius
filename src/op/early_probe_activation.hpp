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
 * @file early_probe_activation.hpp
 * @brief Early Probe Activation of a build-first hash join: the decision, its inputs, and the latch
 *
 * A BUILD_PROBE `sirius_physical_hash_join` normally names its probe producer only once its build
 * data is deposited (Ordinary Probe Activation). Early Probe Activation names the probe producer
 * once, earlier: after Build Layout Completion, when the join's own Publication Session is
 * Terminal, the Channel of every Started Consumer is Terminal or that Consumer's pipeline has
 * finished, and Memory Admission holds. Probe batches then wait in the ordinary repositories; hash
 * probing still waits for each partition's built hash table.
 *
 * `wire_early_probe_activation` runs once per query, after the plan's ports and pipelines exist.
 * For every eligible join it calls `sirius_physical_hash_join::bind_early_probe`, which fills an
 * `early_probe_activation::wiring`, and it registers the Closure Wakes
 * (`sirius_physical_operator::request_on_pipeline_close`) that make `task_creator` ask the join
 * again when a pipeline it waits for has finished.
 *
 * `sirius_physical_hash_join::get_next_task_hint` calls `early_probe_activation::claim` whenever it
 * would wait for its build, and `early_probe_activation::close` whenever Ordinary Probe Activation
 * has taken over. Both run under the join's `op_state_mutex`, which is the only protection of the
 * class's own state. `claim` decides through the pure functions `decide_activation` and
 * `admits_build_progress`.
 *
 * The build's size comes from one source: the `sirius_physical_partition::routing_record` of the
 * join's build PARTITION, which records each batch's bytes and rows when it is deposited. `claim`
 * therefore reads no batch and no repository, and what happens to a build batch after its deposit
 * (the build CONCAT claiming it, a move to host memory, a lock held on it) cannot change the
 * reading. `build_partition_demand` turns the record into the Build-Progress Demand. Build Layout
 * Completion is read from the same record: the build PARTITION's pipeline has finished and every
 * input its tasks claimed has been routed. A pipeline that finished because its query failed does
 * not qualify.
 *
 * Locks `claim` takes while `op_state_mutex` is held: none until the build PARTITION's pipeline has
 * finished (`sirius_pipeline::is_pipeline_finished`, `dynamic_filter_publication_session::terminal`
 * and `sirius_dynamic_filter_set::terminal` are lock-free); from then on the build PARTITION's
 * routing mutex, once per call, which no task contends for any more. Memory Admission is read once
 * per join.
 *
 * A join that is never activated early behaves exactly as without this file.
 */

#pragma once

#include "memory/size_arithmetic.hpp"
#include "op/early_probe_mode.hpp"
#include "sirius_config.hpp"

#include <cucascade/memory/config.hpp>

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string_view>
#include <vector>

namespace cucascade::memory {
class memory_space;
}  // namespace cucascade::memory

namespace sirius::pipeline {
class sirius_pipeline;
}  // namespace sirius::pipeline

namespace sirius::op {

class dynamic_filter_publication_session;
class partition_placement;
class sirius_dynamic_filter_set;
class sirius_physical_partition;
class sirius_physical_operator;
struct dynamic_filter_stats;

/**
 * @brief Why a join was, or was not yet, activated early
 */
enum class activation_verdict : std::uint8_t {
  open,                  ///< Every condition holds
  ineligible,            ///< The join can never be activated early
  build_layout_pending,  ///< The build PARTITION has not routed every build row
  session_pending,       ///< The join's own Publication Session is not Terminal
  channels_pending,      ///< A Started Consumer's Channel is not Terminal
  memory_refused         ///< Memory Admission could not be shown
};

/**
 * @brief The spelling of @p verdict in the `[early_probe]` log line
 */
[[nodiscard]] constexpr std::string_view to_string(activation_verdict verdict) noexcept
{
  switch (verdict) {
    case activation_verdict::open: return "open";
    case activation_verdict::ineligible: return "ineligible";
    case activation_verdict::build_layout_pending: return "build_layout_pending";
    case activation_verdict::session_pending: return "session_pending";
    case activation_verdict::channels_pending: return "channels_pending";
    case activation_verdict::memory_refused: return "memory_refused";
  }
  return "invalid";
}

/**
 * @brief The facts `decide_activation` judges
 */
struct activation_inputs {
  /** @brief Decided when the join is bound */
  bool eligible = false;
  /** @brief The build PARTITION's pipeline has finished and every input it claimed is routed */
  bool build_layout_complete = false;
  /** @brief The join's own Publication Session is Terminal */
  bool session_terminal = false;
  /** @brief Started Consumers whose Channel is not Terminal and whose pipeline has not finished */
  std::size_t pending_channels = 0;
  /** @brief `admits_build_progress` holds for the join's build */
  bool memory_admitted = false;
};

/**
 * @brief Decides Early Probe Activation from @p inputs
 *
 * @return `open` when every condition holds; otherwise the first failing condition in the order
 * eligibility, Build Layout Completion, own session, Channels, Memory Admission
 */
[[nodiscard]] constexpr activation_verdict decide_activation(
  activation_inputs const& inputs) noexcept
{
  if (!inputs.eligible) { return activation_verdict::ineligible; }
  if (!inputs.build_layout_complete) { return activation_verdict::build_layout_pending; }
  if (!inputs.session_terminal) { return activation_verdict::session_pending; }
  if (inputs.pending_channels != 0) { return activation_verdict::channels_pending; }
  if (!inputs.memory_admitted) { return activation_verdict::memory_refused; }
  return activation_verdict::open;
}

/**
 * @brief One GPU's memory as the Memory Admission of Early Probe Activation reads it
 */
struct gpu_headroom {
  std::size_t used_bytes           = 0;  ///< Live reservations plus resident data
  std::size_t stop_threshold_bytes = 0;  ///< Usage at which spilling stops (lower hysteresis edge)
};

/**
 * @brief Whether every GPU stays at or below its spill-stop threshold after the build has finished
 *
 * This is the Memory Admission of Early Probe Activation. Setting the Build-Progress Demand aside
 * first leaves the whole band between the spill-stop and spill-start thresholds free for early
 * probe output before ordinary backpressure begins.
 *
 * @param headroom One `gpu_headroom` per GPU of the query
 * @param demand_bytes The Build-Progress Demand of each GPU, in the order of @p headroom
 * @return true iff `used + demand <= stop` on every GPU and no demand is left without a GPU
 */
template <std::ranges::input_range Headroom, std::ranges::input_range Demand>
  requires std::convertible_to<std::ranges::range_reference_t<Headroom>, gpu_headroom const&> &&
           std::convertible_to<std::ranges::range_reference_t<Demand>, std::size_t>
[[nodiscard]] constexpr bool admits_build_progress(Headroom&& headroom,
                                                   Demand&& demand_bytes) noexcept
{
  auto demand           = std::ranges::begin(demand_bytes);
  auto const demand_end = std::ranges::end(demand_bytes);
  for (gpu_headroom const& gpu : headroom) {
    std::size_t needed = 0;
    if (demand != demand_end) {
      needed = *demand;
      ++demand;
    }
    if (gpu.used_bytes > gpu.stop_threshold_bytes ||
        needed > gpu.stop_threshold_bytes - gpu.used_bytes) {
      return false;
    }
  }
  return demand == demand_end;
}

/**
 * @brief The GPU memory one build partition needs from landing on its GPU until its hash table is
 * built
 *
 * The partition's batches land on the GPU (@p bytes). The build CONCAT writes them into one table
 * of the same size and releases them, and the join then builds its hash table over that table at
 * `config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW` per row. So the partition holds twice its bytes
 * while it is concatenated, and its bytes plus the hash table from then on. The result is the
 * larger of the two.
 *
 * This is the cost model that selects BUILD_PROBE (`compute_hash_join_partition_strategy`), applied
 * to what was really routed to the partition instead of to an average per GPU, so an uneven hash
 * split is counted. The result is never below that model. What the model leaves out is left out
 * here as well: the slots cuDF adds when it rounds a hash table's capacity, and a key column the
 * join restores from a compressed carrier and keeps beside its hash table.
 *
 * The landing is charged whether or not the bytes are on the GPU now. Build data waiting for its
 * CONCAT is idle repository data, which the downgrade executor moves to host memory first, so where
 * it resides is not a fact the build can rely on. Bytes already on the GPU are part of its measured
 * usage as well, so for them the result is too high by what the GPU already holds.
 *
 * @param bytes The bytes routed to the partition, as `sirius_physical_partition::routing_record`
 * counts them
 * @param rows The rows routed to the partition
 * @return The bytes to set aside on the partition's GPU, saturating
 */
[[nodiscard]] constexpr std::size_t build_partition_demand(std::size_t bytes,
                                                           std::size_t rows) noexcept
{
  auto const hash_table =
    memory::saturating_mul(rows, config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW);
  return memory::saturating_add(bytes, std::max(bytes, hash_table));
}

/**
 * @brief Adds one build partition's share of the Build-Progress Demand
 *
 * The partition is charged to the GPU it is placed on. A partition that is unpinned, or placed on a
 * GPU outside @p gpu_ids, may be built anywhere and is charged to every GPU.
 *
 * @param[in,out] demand_bytes Demand per GPU, in the order of @p gpu_ids; sums saturate
 * @param gpu_ids The device IDs of the query's GPUs
 * @param placed_on The GPU the partition is placed on, or nullopt when unpinned
 * @param partition_demand_bytes The partition's `build_partition_demand`
 */
constexpr void charge_build_partition(std::span<std::size_t> demand_bytes,
                                      std::span<int const> gpu_ids,
                                      std::optional<int> placed_on,
                                      std::size_t partition_demand_bytes) noexcept
{
  auto const pinned = placed_on && std::ranges::find(gpu_ids, *placed_on) != gpu_ids.end();
  auto const count  = std::min(demand_bytes.size(), gpu_ids.size());
  for (std::size_t index = 0; index < count; ++index) {
    if (pinned && *placed_on != gpu_ids[index]) { continue; }
    demand_bytes[index] = memory::saturating_add(demand_bytes[index], partition_demand_bytes);
  }
}

/**
 * @brief The GPU that decides `admits_build_progress`: the one with the least room left below its
 * spill-stop threshold once its demand is set aside
 *
 * If this GPU admits its demand, every GPU does.
 *
 * @param headroom One `gpu_headroom` per GPU of the query
 * @param demand_bytes The Build-Progress Demand of each GPU, in the order of @p headroom; a missing
 * entry counts as zero
 * @return The index of that GPU, the first of equals, or nullopt when @p headroom is empty
 */
[[nodiscard]] constexpr std::optional<std::size_t> deciding_gpu(
  std::span<gpu_headroom const> headroom, std::span<std::size_t const> demand_bytes) noexcept
{
  if (headroom.empty()) { return std::nullopt; }
  auto const needed = [&](std::size_t index) {
    return memory::saturating_add(headroom[index].used_bytes,
                                  index < demand_bytes.size() ? demand_bytes[index] : 0);
  };
  std::size_t decider = 0;
  for (std::size_t index = 1; index < headroom.size(); ++index) {
    // stop(index) - needed(index) < stop(decider) - needed(decider), without going below zero.
    if (memory::saturating_add(headroom[index].stop_threshold_bytes, needed(decider)) <
        memory::saturating_add(headroom[decider].stop_threshold_bytes, needed(index))) {
      decider = index;
    }
  }
  return decider;
}

/**
 * @brief A Consumer that naming a join's probe producer can start before any lower build-first hash
 * join activates its own probe side
 */
struct started_consumer {
  /** @brief The Channel the Consumer reads */
  std::shared_ptr<sirius_dynamic_filter_set const> channel;
  /** @brief The pipeline the Consumer runs in; a finished pipeline needs no Channel */
  std::shared_ptr<pipeline::sirius_pipeline const> pipeline;
};

/**
 * @brief The Started Consumers below @p probe_head
 *
 * Walks from @p probe_head through each operator's input ports to the first operator of the port's
 * source pipeline. Every pipeline reached contributes the Consumers of its scan and of its filter
 * operators. A build-first hash join contributes only what lies behind its other ports: its probe
 * side starts later, by the join's own activation, and so do the operators that follow it in its
 * pipeline. Every other operator is followed through all its ports, which may list a Consumer that
 * starts later; that can only delay an activation, never start a scan before its filters.
 *
 * @param probe_head The first operator of the pipeline that feeds a join's probe port
 * @return One entry per distinct Channel, or nullopt when the plan is deeper than the walk supports
 */
[[nodiscard]] std::optional<std::vector<started_consumer>> started_consumers(
  sirius_physical_operator const& probe_head);

/**
 * @brief The one-time Early Probe Activation of one hash join
 *
 * Owned by its `sirius_physical_hash_join`. `bind` runs before execution; every other member runs
 * under the join's `op_state_mutex`. An unbound object never activates.
 */
class early_probe_activation final {
 public:
  /**
   * @brief One GPU of the query, as Memory Admission reads it
   */
  struct memory_admission_space {
    cucascade::memory::memory_space const* space = nullptr;  ///< The GPU's memory space
    std::size_t capacity_bytes                   = 0;        ///< The space's configured capacity
    std::size_t stop_threshold_bytes             = 0;  ///< The space's configured spill-stop usage
  };

  /**
   * @brief Everything `claim` reads; fixed once bound
   */
  struct wiring {
    /** @brief The join's operator ID, for the log line */
    std::size_t join_id = 0;
    /** @brief Whether the join's Publication Plan is enabled */
    bool has_filter_plan = false;
    /** @brief The build PARTITION's pipeline */
    std::shared_ptr<pipeline::sirius_pipeline const> build_layout;
    /** @brief The build PARTITION, whose `routing_record` is the source of the build's bytes */
    sirius_physical_partition const* build_partition = nullptr;
    /** @brief The join's own Publication Session */
    dynamic_filter_publication_session const* session = nullptr;
    /** @brief The join's Started Consumers */
    std::vector<started_consumer> started;
    /** @brief The query's GPUs */
    std::vector<memory_admission_space> spaces;
    /** @brief Receives the two early-probe counters; may be null */
    dynamic_filter_stats* stats = nullptr;
  };

  /**
   * @brief Arms the join for one Early Probe Activation
   *
   * Call once, before execution.
   */
  void bind(wiring value) noexcept;

  /**
   * @brief Activates the join early if every condition holds now
   *
   * Evaluates the conditions afresh on every call while the join is armed. While Build Layout
   * Completion, the join's session or a Channel is pending, a false result changes nothing but the
   * recorded verdict and the evaluation count. Memory Admission is read on the first call that
   * finds every other condition true: a refusal is final and closes the object, so the join keeps
   * Ordinary Probe Activation. Logs the `[early_probe]` line when it activates or closes. A failure
   * while reading the conditions is logged, closes the object, and is reported as not activated.
   *
   * @param placement The join's partition placement, or null when none is installed (charged as
   * unpinned)
   * @return true exactly once: on the call that activates the join
   */
  [[nodiscard]] bool claim(partition_placement const* placement) noexcept;

  /**
   * @brief Ends the armed state without activating: Ordinary Probe Activation took over, or the
   * join finalized
   *
   * Logs the `[early_probe]` line if the join was still armed; otherwise a no-op.
   */
  void close() noexcept;

  /**
   * @brief The verdict of the latest `claim`, or `build_layout_pending` before the first, or
   * `ineligible` when unbound
   */
  [[nodiscard]] activation_verdict last_verdict() const noexcept { return _verdict; }

  /**
   * @brief The join's Started Consumers; empty when unbound
   */
  [[nodiscard]] std::span<started_consumer const> started() const noexcept
  {
    return _wiring.started;
  }

  /**
   * @brief Whether a later `claim` can still activate the join
   */
  [[nodiscard]] bool armed() const noexcept { return _state == state::armed; }

  /**
   * @brief Whether `claim` has activated the join
   */
  [[nodiscard]] bool activated() const noexcept { return _state == state::activated; }

 private:
  enum class state : std::uint8_t { ineligible, armed, activated, closed };

  /// The Memory Admission reading on the `deciding_gpu`.
  struct deciding_reading {
    int gpu_id               = -1;  ///< Device ID
    std::size_t demand_bytes = 0;   ///< Its Build-Progress Demand
    gpu_headroom headroom;          ///< Its usage and spill-stop threshold
  };

  /// What the evaluations measured, for the log line.
  struct measurement {
    std::size_t evaluations      = 0;         ///< Calls of `claim` while armed
    std::size_t pending_channels = 0;         ///< As in `activation_inputs`
    std::optional<deciding_reading> decider;  ///< Empty until read, and when there is no GPU
  };

  [[nodiscard]] activation_verdict evaluate(partition_placement const* placement);
  [[nodiscard]] bool memory_admitted(partition_placement const* placement,
                                     std::span<std::size_t const> partition_demand);
  void leave_armed(state next) noexcept;

  wiring _wiring;
  measurement _measured;
  state _state                = state::ineligible;
  activation_verdict _verdict = activation_verdict::ineligible;
};

/**
 * @brief The GPUs of a query as Memory Admission reads them
 *
 * Capacity and spill-stop usage come from each GPU's configuration, because a `memory_space`
 * exposes neither.
 *
 * @param gpu_spaces The engine's GPU memory spaces
 * @param configs The engine's memory space configurations
 * @param active_gpu_ids The device IDs of the GPUs the query runs on
 * @return One entry per ID in @p active_gpu_ids, in that order; empty, with a warning logged, when
 * any of those GPUs has no memory space or no configuration, since Memory Admission cannot be shown
 * without measuring every GPU the build may use
 */
[[nodiscard]] std::vector<early_probe_activation::memory_admission_space> memory_admission_spaces(
  std::span<cucascade::memory::memory_space const* const> gpu_spaces,
  std::span<cucascade::memory::memory_space_config const> configs,
  std::span<int const> active_gpu_ids);

/**
 * @brief Binds Early Probe Activation for every eligible hash join of a converted plan
 *
 * Call once per query, after `materialize_repository_wiring` has created the ports and
 * `planner::query` has told every operator its pipeline, and before the query starts. For each
 * `sirius_physical_hash_join` that `sirius_physical_hash_join::bind_early_probe` accepts, registers
 * two kinds of Closure Wake targeting the join: on its own build PARTITION, and on the Construction
 * Site of every other join that publishes into the Channel of one of its Started Consumers. A
 * Construction Site's pipeline finishes no earlier than its session becomes Terminal, so these
 * wakes are the notifications of "Build Layout Completion" and "last Producer Terminal".
 *
 * @param pipelines The query's scheduled pipelines
 * @param spaces The query's GPUs, from `memory_admission_spaces`; when empty, every armed join is
 * refused Memory Admission
 * @param stats Receives the early-probe counters; may be null
 */
void wire_early_probe_activation(
  std::span<std::shared_ptr<pipeline::sirius_pipeline> const> pipelines,
  std::span<early_probe_activation::memory_admission_space const> spaces,
  dynamic_filter_stats* stats);

}  // namespace sirius::op
