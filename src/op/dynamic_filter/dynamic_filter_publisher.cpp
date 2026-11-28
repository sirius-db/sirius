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

#include "op/dynamic_filter/dynamic_filter_publisher.hpp"

#include "log/logging.hpp"
#include "memory/size_arithmetic.hpp"
#include "op/dynamic_filter/bloom_sizing.hpp"
#include "op/dynamic_filter/build_filter_construction.hpp"
#include "op/dynamic_filter/construction_plan.hpp"
#include "op/dynamic_filter/detail/accumulated_bloom_builder.hpp"
#include "op/dynamic_filter/detail/accumulation_failure.hpp"
#include "op/dynamic_filter/dynamic_filter_key_domain.hpp"
#include "op/dynamic_filter/dynamic_filter_key_outcome.hpp"
#include "op/dynamic_filter/dynamic_filter_replica_space.hpp"
#include "op/dynamic_filter/dynamic_filter_source_policy.hpp"
#include "op/dynamic_filter/dynamic_filter_stats.hpp"
#include "op/dynamic_filter/post_unlock_actions.hpp"
#include "op/dynamic_filter/sirius_dynamic_filter.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/scalar/scalar.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <rmm/aligned.hpp>
#include <rmm/cuda_device.hpp>
#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <chrono>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius::op {

namespace {

using completion = sirius_dynamic_filter_set::completion;

using detail::classify_failure;
using detail::count_failure;
using detail::recoverable;

/// A field of the publication counters; a reason an attempt ended is counted by setting it to one.
using counter_field = std::uint64_t dynamic_filter_stats_snapshot::*;

/**
 * @brief A counter that ends an attempt, with the name the attempt's `[dynamic_filter_key]` lines
 * carry
 */
struct attempt_counter {
  counter_field field;
  std::string_view name;
};

namespace attempt_counters {
using counts = dynamic_filter_stats_snapshot;
constexpr attempt_counter skipped_inventory{&counts::accumulations_skipped_inventory,
                                            "accumulations_skipped_inventory"};
constexpr attempt_counter skipped_admission{&counts::accumulations_skipped_admission,
                                            "accumulations_skipped_admission"};
constexpr attempt_counter skipped_transient{&counts::accumulations_skipped_transient,
                                            "accumulations_skipped_transient"};
constexpr attempt_counter skipped_error{&counts::accumulations_skipped_error,
                                        "accumulations_skipped_error"};
constexpr attempt_counter incomplete{&counts::accumulations_incomplete, "accumulations_incomplete"};
constexpr attempt_counter abandoned{&counts::accumulations_abandoned, "accumulations_abandoned"};
constexpr attempt_counter targets_drained{&counts::publications_skipped_targets_drained,
                                          "publications_skipped_targets_drained"};
/**
 * @brief Counts every failed or cancelled attempt, so it names the end of one without a specific
 * counter.
 */
constexpr std::string_view publications_failed = "publications_failed";
}  // namespace attempt_counters

/**
 * @brief The counter `detail::count_failure` sets for a failure of `kind` that ends an attempt
 */
[[nodiscard]] constexpr std::string_view failure_counter_name(
  detail::accumulation_failure kind) noexcept
{
  switch (kind) {
    case detail::accumulation_failure::ADMISSION: return attempt_counters::skipped_admission.name;
    case detail::accumulation_failure::TRANSIENT: return attempt_counters::skipped_transient.name;
    case detail::accumulation_failure::ERROR:
    case detail::accumulation_failure::LEAK: return attempt_counters::skipped_error.name;
  }
  return attempt_counters::skipped_error.name;
}

/**
 * @brief The counter a certification decline of `reason` sets
 */
[[nodiscard]] constexpr counter_field decline_counter(construction_decline reason) noexcept
{
  using counts = dynamic_filter_stats_snapshot;
  switch (reason) {
    case construction_decline::INPUT_SHAPE:
    case construction_decline::INVENTORY_MISMATCH: return &counts::accumulations_skipped_inventory;
    case construction_decline::PIPELINE_BARRIER:
      return &counts::accumulations_declined_pipeline_barrier;
    case construction_decline::PORT_DIRECTIVE:
      return &counts::accumulations_declined_port_directive;
    case construction_decline::UNREADABLE_ARRIVAL:
      return &counts::accumulations_declined_unreadable_arrival;
    case construction_decline::COMPRESSED_ARRIVAL:
      return &counts::accumulations_declined_compressed_arrival;
  }
  return &counts::accumulations_skipped_inventory;
}

/**
 * @brief The key reason for an attempt that ended with `result` before its filters reached the
 * fan-out
 */
[[nodiscard]] constexpr dynamic_filter_key_reason attempt_reason(completion result) noexcept
{
  switch (result) {
    case completion::CANCELLED: return dynamic_filter_key_reason::ATTEMPT_CANCEL;
    case completion::FAILED: return dynamic_filter_key_reason::ATTEMPT_FAIL;
    case completion::PUBLISHED:
    case completion::SKIPPED: return dynamic_filter_key_reason::ATTEMPT_SKIP;
  }
  return dynamic_filter_key_reason::ATTEMPT_SKIP;
}

/**
 * @brief The probe storage type of every binding, per admitted key of @p plan; a key that no
 * binding reads has none.
 */
std::vector<std::vector<cudf::data_type>> binding_probe_types(
  dynamic_filter_publish_plan const& plan)
{
  std::vector<std::vector<cudf::data_type>> probe_types(plan.admitted_keys().size());
  for (auto const& target : plan.probe_targets()) {
    for (auto const& binding : target.key_bindings) {
      probe_types[binding.admitted_key_index].push_back(binding.probe_storage_type);
    }
  }
  return probe_types;
}

/**
 * @brief Whether at least one probe binding of admitted key `key_index` can read a membership
 * filter stored as `domain`
 *
 * Checks only type compatibility, which the plan fixes. Ignores whether the binding's channel
 * still accepts filters, which `fan_out` also checks at run time.
 */
[[nodiscard]] bool membership_reaches_a_binding(
  dynamic_filter_publish_plan const& plan,
  std::size_t key_index,
  std::optional<membership_key_domain> const& domain) noexcept
{
  return std::ranges::any_of(plan.probe_targets(), [&](auto const& target) {
    return std::ranges::any_of(target.key_bindings, [&](auto const& binding) {
      return binding.admitted_key_index == key_index &&
             (binding.probe_storage_type.id() == cudf::type_id::EMPTY || !domain.has_value() ||
              membership_probe_compatible(*domain, binding.probe_storage_type));
    });
  });
}

/**
 * @brief The smallest L2 cache size across the Replica GPUs, or the current GPU's when there
 * are none; 0 when any size is unavailable
 */
std::size_t device_l2_cache_bytes(
  std::span<dynamic_filter_replica_space const> replica_spaces) noexcept
{
  if (replica_spaces.empty()) {
    int current = -1;
    if (cudaGetDevice(&current) != cudaSuccess) { return 0; }
    int l2 = 0;
    return cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, current) == cudaSuccess && l2 > 0
             ? static_cast<std::size_t>(l2)
             : 0;
  }

  std::size_t minimum = std::numeric_limits<std::size_t>::max();
  for (auto const& target : replica_spaces) {
    auto const device_id = target.get_gpu_space().get_device_id();
    int l2               = 0;
    if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device_id) != cudaSuccess || l2 <= 0) {
      return 0;
    }
    minimum = std::min(minimum, static_cast<std::size_t>(l2));
  }
  return minimum == std::numeric_limits<std::size_t>::max() ? 0 : minimum;
}

/**
 * @brief The filters one admitted key publishes; a null filter publishes nothing.
 */
struct key_filters {
  std::shared_ptr<sirius_dynamic_filter> zone_map;
  /// The type the zone map bounds carry: the key's recorded storage type.
  cudf::data_type zone_map_type{cudf::type_id::EMPTY};
  std::shared_ptr<sirius_dynamic_filter> membership;
  /// The domain the membership filter was built over.
  std::optional<membership_key_domain> membership_domain;
  membership_filter_kind membership_kind =
    membership_filter_kind::none;   ///< Kind of the membership filter
  std::size_t membership_size = 0;  ///< Its IN-list key count or Bloom array bytes
};

struct fanout_counts {
  std::size_t active_targets      = 0;
  std::size_t pushed              = 0;
  std::size_t incompatible_probes = 0;
};

/**
 * @brief Pushes `filters`, indexed by admitted key, to every binding of every target of `plan`
 * that still accepts filters.
 *
 * A zone map lowers to literals of its bound type against the probe column, so it goes only to a
 * binding of a zone-map-accepting target that probes at exactly that type (an EMPTY probe type
 * suppresses it). A membership filter converts per element, so it serves any probe carrier its key
 * domain accepts (`membership_probe_compatible`, the rule `compute_mask` applies); a binding whose
 * recorded probe type the domain cannot read would decline every batch, so it gets no filter, while
 * an EMPTY probe type (no cuDF mapping recorded) is left to the runtime check. Every push succeeds
 * or fails without allocating, so a fan-out cannot stop part way.
 *
 * @param pushed_bindings Incremented, per admitted key, for each binding that received at least one
 * of that key's filters
 * @param on_first_push Invoked once, when a channel first accepts a filter
 */
template <std::invocable OnFirstPush>
fanout_counts fan_out(dynamic_filter_publish_plan const& plan,
                      std::span<sirius_dynamic_filter_set::producer const> producers,
                      std::span<key_filters const> filters,
                      std::span<std::size_t> pushed_bindings,
                      OnFirstPush&& on_first_push) noexcept
{
  fanout_counts counts;
  for (std::size_t i = 0; i < filters.size(); ++i) {
    if (filters[i].membership) {
      filters[i].membership->set_preserve_nulls(plan.admitted_keys()[i].preserve_nulls);
    }
  }
  auto const push = [&](sirius_dynamic_filter_set::producer const& producer,
                        std::size_t ordinal,
                        std::shared_ptr<sirius_dynamic_filter> const& filter) noexcept {
    if (!producer.push_filter(ordinal, filter)) { return false; }
    if (counts.pushed++ == 0) { std::invoke(on_first_push); }
    return true;
  };
  auto const& probe_targets = plan.probe_targets();
  for (std::size_t target_index = 0; target_index < probe_targets.size(); ++target_index) {
    auto const& target = probe_targets[target_index];
    if (!target.filter_set || !target.filter_set->accepting_filters()) { continue; }
    ++counts.active_targets;
    auto const& producer = producers[target_index];
    for (auto const& binding : target.key_bindings) {
      auto const& key = filters[binding.admitted_key_index];
      bool received   = false;
      if (key.zone_map && !plan.admitted_keys()[binding.admitted_key_index].preserve_nulls &&
          target.accepts_zone_map_filters && binding.probe_storage_type == key.zone_map_type) {
        received = push(producer, binding.channel_push_ordinal, key.zone_map);
      }
      if (received) { ++pushed_bindings[binding.admitted_key_index]; }
      if (!key.membership) { continue; }
      if (binding.probe_storage_type.id() != cudf::type_id::EMPTY &&
          key.membership_domain.has_value() &&
          !membership_probe_compatible(*key.membership_domain, binding.probe_storage_type)) {
        sirius::log::log_noexcept([&] {
          SIRIUS_LOG_DEBUG(
            "[dynamic_filter_publication_session] dynamic filter key {}: membership filter not "
            "pushed to "
            "channel ordinal {}: probe storage type id {} is not a carrier of the key family.",
            binding.admitted_key_index,
            binding.channel_push_ordinal,
            static_cast<int32_t>(binding.probe_storage_type.id()));
        });
        ++counts.incompatible_probes;
        continue;
      }
      if (push(producer, binding.channel_push_ordinal, key.membership) && !received) {
        ++pushed_bindings[binding.admitted_key_index];
      }
    }
  }
  return counts;
}

void merge_across_ranks(cross_rank_filter_merge& merge,
                        std::vector<key_filters>& per_key,
                        ::cuda::stream_ref stream);
void merge_without_filters(dynamic_filter_publish_plan const& plan) noexcept;

}  // namespace

//===----------------------------------------------------------------------===//
// dynamic_filter_publication_session::state
//===----------------------------------------------------------------------===//
struct dynamic_filter_publication_session::state {
  /**
   * @brief The phases of a dynamic filter publication session.
   *
   * Healthy: OPEN -> COLLECTING -> PUBLISHING -> TERMINAL, or OPEN -> TERMINAL (a decline, or a
   * begin that constructs nothing).
   * Corrupt: any state may transition to TERMINAL.
   */
  enum class phase {
    OPEN,        ///< A producer may still register on the plan's channels
    COLLECTING,  ///< Construction accepts contributions from certified build batches
    PUBLISHING,  ///< The Publishing Task owns publication
    TERMINAL  ///< The session has completed, cancelled, or failed; no further producer registration
  };

  explicit state(dynamic_filter_publish_plan value, dynamic_filter_stats* sink)
    : plan(std::move(value)), stats(sink)
  {
    // For each target channel in the plan, register a producer and retain the handle
    producers.reserve(plan.probe_targets().size());
    channels.reserve(plan.probe_targets().size());
    for (auto const& target : plan.probe_targets()) {
      std::vector<std::size_t> columns;
      columns.reserve(target.key_bindings.size());
      for (auto const& binding : target.key_bindings) {
        columns.push_back(binding.channel_push_ordinal);
      }
      producers.push_back(target.filter_set->register_producer(std::move(columns)));
      channels.push_back(target.filter_set);
    }
    auto const probe_types = binding_probe_types(plan);
    for (std::size_t index = 0; index < probe_types.size(); ++index) {
      if (probe_types[index].empty()) { continue; }
      auto const& key = plan.admitted_keys()[index];
      key_lines.push_back({.admitted_key_index      = index,
                           .planner_condition_index = key.planner_condition_index,
                           .build_key_ordinal       = key.build_key_ordinal});
    }
    if (stats && plan.enabled()) {
      stats->producers_enabled.fetch_add(1, std::memory_order_relaxed);
    }
  }

  void seal() noexcept
  {
    if (sealed) { return; }
    for (auto const& channel : channels) {
      channel->freeze_registration();
    }
    sealed = true;
  }

  /**
   * @brief Finishes every producer with @p result and enters TERMINAL, once; with
   * `account_attempt`, also counts the claimed attempt as finished or failed. The caller holds the
   * mutex.
   *
   * @return The key lines to log once the mutex is released; empty after the first call
   */
  [[nodiscard]] post_unlock_actions complete(completion result,
                                             bool account_attempt = false) noexcept
  {
    if (current == phase::TERMINAL) { return {}; }
    for (auto const& producer : producers) {
      producer.finish(result);
    }
    current = phase::TERMINAL;
    terminal.store(true, std::memory_order_release);
    if (stats && account_attempt) {
      if (result == completion::PUBLISHED || result == completion::SKIPPED) {
        stats->publications_finished.fetch_add(1, std::memory_order_relaxed);
      } else {
        // result == completion::CANCELLED or completion::FAILED
        stats->publications_failed.fetch_add(1, std::memory_order_relaxed);
      }
    }
    for (auto& line : key_lines) {
      line.join = identity;
    }
    return post_unlock_actions{std::move(key_lines)};
  }

  /**
   * @brief Replaces every key line's outcome with `outcome`.
   *
   * The caller holds the mutex.
   */
  void set_key_lines(dynamic_filter_key_outcome const& outcome) noexcept
  {
    for (auto& line : key_lines) {
      line.outcome = outcome;
    }
  }

  /**
   * @brief Replaces every key line's outcome with its key's entry of `by_key`, indexed by admitted
   * key.
   *
   * The caller holds the mutex.
   */
  void record_key_outcomes(std::span<dynamic_filter_key_outcome const> by_key) noexcept
  {
    for (auto& line : key_lines) {
      if (line.admitted_key_index < by_key.size()) {
        line.outcome = by_key[line.admitted_key_index];
      }
    }
  }

  /**
   * @brief Ends, with `reason`, every key line the attempt had not constructed when it ended.
   *
   * The caller holds the mutex.
   */
  void end_unconstructed_lines(dynamic_filter_key_reason reason, std::string_view counter) noexcept
  {
    for (auto& line : key_lines) {
      auto& outcome = line.outcome;
      if (outcome.reason != dynamic_filter_key_reason::NOT_CONSTRUCTED) { continue; }
      outcome = {.rows          = outcome.rows,
                 .valid_rows    = outcome.valid_rows,
                 .reason        = reason,
                 .reason_detail = counter};
    }
  }

  void record(dynamic_filter_stats_snapshot const& counts) noexcept
  {
    if (stats) { stats->add(counts); }
  }

  [[nodiscard]] bool targets_accepting() const noexcept
  {
    return std::ranges::any_of(channels,
                               [](auto const& channel) { return channel->accepting_filters(); });
  }

  /**
   * @brief Ends the attempt with @p result unless it already has one. The caller holds the mutex.
   */
  void end_attempt(completion result) noexcept
  {
    if (!accumulation_result) { accumulation_result = result; }
    input_closed = true;
  }

  /**
   * @brief Counts @p reason in the attempt's outcome, then ends the attempt with @p result. The
   * caller holds the mutex.
   */
  void end_attempt(completion result, attempt_counter const& reason) noexcept
  {
    outcome.*reason.field = 1;
    if (!accumulation_result) { ending_counter = reason.name; }
    end_attempt(result);
  }

  /**
   * @brief Counts a failure of `kind`, then ends the attempt: skipped when the failure is
   * recoverable, failed otherwise.
   *
   * The caller holds the mutex.
   */
  void end_attempt_on_failure(detail::accumulation_failure kind) noexcept
  {
    count_failure(outcome, kind);
    if (!accumulation_result) { ending_counter = failure_counter_name(kind); }
    end_attempt(recoverable(kind) ? completion::SKIPPED : completion::FAILED);
  }

  /**
   * @brief Locks the mutex, then ends the attempt as skipped for @p reason.
   */
  void skip_locked(attempt_counter const& reason) noexcept
  {
    std::scoped_lock lock(mutex);
    end_attempt(completion::SKIPPED, reason);
  }

  /**
   * @brief Ends the attempt if no channel accepts filters, and returns whether it did.
   *
   * The caller holds the mutex. Under
   * `dynamic_filter_publication_policy::publish_when_empty_or_drained` the closed channels are
   * counted but the attempt goes on: the other processes' cross-rank merge waits on this process's
   * part.
   */
  [[nodiscard]] bool end_if_channels_closed() noexcept
  {
    if (targets_accepting()) { return false; }
    if (!plan.policy().publish_when_empty_or_drained) {
      end_attempt(completion::SKIPPED, attempt_counters::targets_drained);
      return true;
    }
    outcome.publications_skipped_targets_drained = 1;
    return false;
  }

  /**
   * @brief Ends the attempt if cancellation or closed channels forbid a fan-out, and returns
   * whether it did.
   *
   * The caller holds the mutex.
   */
  [[nodiscard]] bool end_if_fanout_forbidden() noexcept
  {
    if (cancelled) {
      end_attempt(completion::CANCELLED);
      return true;
    }
    return end_if_channels_closed();
  }

  /**
   * @brief Completes an ended accumulation once no operation is active, recording its outcome.
   *
   * Key lines the attempt never published end with the attempt's reason: the counter that ended it,
   * or `publications_failed` for a cancellation or failure without one.
   *
   * @return The key lines to log; the caller dispatches them
   */
  [[nodiscard]] post_unlock_actions settle() noexcept
  {
    post_unlock_actions actions;
    std::optional<completion> settled;
    bool leave_merge = false;
    {
      std::scoped_lock lock(mutex);
      if (inventory && current != phase::TERMINAL && active_operations == 0 &&
          accumulation_result) {
        settled = accumulation_result;
        record(outcome);
        if (!ending_counter.empty()) {
          end_unconstructed_lines(attempt_reason(*settled), ending_counter);
        } else if (*settled == completion::CANCELLED || *settled == completion::FAILED) {
          end_unconstructed_lines(attempt_reason(*settled), attempt_counters::publications_failed);
        }
        actions.append(complete(*settled, true));
        leave_merge = plan.cross_rank_merge() != nullptr && !std::exchange(merge_started, true);
      }
    }
    // The other ranks wait on this rank's share of each key's merge, which it ended without.
    if (leave_merge) { merge_without_filters(plan); }
    if (settled) {
      sirius::log::log_noexcept([&] {
        SIRIUS_LOG_DEBUG("[dynamic_filter_publication_session] accumulation settled: outcome={}",
                         static_cast<int>(*settled));
      });
    }
    return actions;
  }

  /**
   * @brief Marks one contribution or publication active while claimed, and settles the session when
   * it ends.
   *
   * Every contribute() and publish_if_final() holds an active_operation guard. The last
   * active operation settles the session, transitioning it to TERMINAL. This is deliberately
   * distinct from deciding the outcome: the decision (via end_attempt(result)) records the
   * accumulation_result, and then settle() ensures the producers finish.
   *
   * Transitions the session PUBLISHING -> TERMINAL when the last active operation ends.
   */
  struct active_operation {
    state& owner;
    bool claimed = false;

    explicit active_operation(state& value) noexcept : owner{value} {}
    active_operation(active_operation const&)            = delete;
    active_operation& operator=(active_operation const&) = delete;

    ~active_operation() noexcept
    {
      if (claimed) {
        std::scoped_lock lock(owner.mutex);
        --owner.active_operations;
      }
      owner.settle().dispatch();
    }
  };

  /**
   * @brief Ends the attempt without publishing when every planned key has become a Shadowed Key
   * since `begin`, and returns whether it did.
   *
   * The Channels are read again and judged by `construction_shadowed`. The planned keys' lines end
   * `SHADOWED_LATE`; the leased storage is released as for any attempt that ends before it
   * finishes.
   */
  [[nodiscard]] bool end_if_shadowed()
  {
    auto bindings = binding_facts_of(plan);
    read_published_filters(plan, bindings);
    auto const& planned = construction->plan();
    if (!construction_shadowed(planned, bindings, plan.decode_membership_cap())) { return false; }
    std::scoped_lock lock(mutex);
    for (auto const& key : planned.keys) {
      auto const line = std::ranges::find(
        key_lines, key.admitted_key_index, &dynamic_filter_key_line::admitted_key_index);
      if (line != key_lines.end() &&
          line->outcome.reason == dynamic_filter_key_reason::NOT_CONSTRUCTED) {
        line->outcome.reason = dynamic_filter_key_reason::SHADOWED_LATE;
      }
    }
    outcome.keys_skipped_shadowed_late = planned.keys.size();
    end_attempt(completion::SKIPPED);
    return true;
  }

  /**
   * @brief Constructs every planned filter on the Publishing GPU, replicates the exact filters and
   * zone maps, then fans out.
   *
   * Runs on the Publishing Task.
   */
  void publish(cucascade::memory::memory_space const& task_space, ::cuda::stream_ref stream)
  {
    try {
      {
        std::scoped_lock lock(mutex);
        if (accumulation_result || end_if_fanout_forbidden()) { return; }
      }
      // Construction runs on the task's stream, so the task's GPU is the Publishing GPU.
      if (task_space.get_tier() != cucascade::memory::Tier::GPU) {
        throw detail::accumulation_invariant_error{"publication task space must be a GPU space"};
      }
      // Finishing merges and replicates every filter, so it is not worth doing for filters that a
      // stronger one, published since `begin`, now keeps every Consumer from selecting.
      if (end_if_shadowed()) { return; }
      auto constructed = construction->finish(
        {.space = task_space, .stream = stream, .scratch = task_space.get_default_allocator()});
      if (!constructed) {
        skip_locked(attempt_counters::skipped_admission);
        return;
      }
      auto const& transfer = constructed->bloom;
      auto const& planned  = construction->plan().keys;
      std::vector<key_filters> per_key(plan.admitted_keys().size());
      {
        nvtx_scoped_range replicate_range{"dynfilter::replicate_devices"};
        // Bloom filters reached every replica GPU while finishing; the Publishing GPU's exact
        // filters and zone maps are copied to the others here, before any channel sees them.
        auto const replicate = [&](std::shared_ptr<sirius_dynamic_filter> const& filter) {
          if (!filter || filter->kind() == sirius_dynamic_filter_kind::BLOOM) { return; }
          auto* replicable = dynamic_cast<sirius_device_replicable*>(filter.get());
          if (replicable == nullptr) {
            throw detail::accumulation_invariant_error{
              "a published device-backed dynamic filter must implement sirius_device_replicable"};
          }
          replicable->replicate_to_devices(plan.replica_spaces());
        };
        for (std::size_t index = 0; index < planned.size(); ++index) {
          auto const& built = constructed->keys[index];
          replicate(built.zone_map);
          replicate(built.membership);
          auto& key             = per_key[built.admitted_key_index];
          key.zone_map          = built.zone_map;
          key.zone_map_type     = planned[index].recorded_type;
          key.membership        = built.membership;
          key.membership_domain = built.domain;
          if (auto const* exact = std::get_if<exact_membership>(&planned[index].membership)) {
            key.membership_kind = exact->kind;
            key.membership_size = exact->valid_rows;
          } else if (auto const* bloom =
                       std::get_if<bloom_membership>(&planned[index].membership)) {
            key.membership_kind = membership_filter_kind::bloom;
            key.membership_size = sirius_dynamic_bloom_filter::estimated_bytes(bloom->sized_rows);
          }
          // The filter carries the estimate its key was planned and judged with. A cross-rank merge
          // adds the other processes' keys, so this process's estimate is not proven for it.
          auto const& candidate = planned[index].candidate;
          if (built.membership && candidate.estimated_keep) {
            built.membership->set_estimated_selectivity(
              *candidate.estimated_keep,
              candidate.estimate_proven && plan.cross_rank_merge() == nullptr);
          }
        }
      }
      {
        std::scoped_lock lock(mutex);
        outcome.filters_skipped_construction_admission +=
          constructed->counts.filters_skipped_construction_admission;
        outcome.filters_skipped_construction_invariant +=
          constructed->counts.filters_skipped_construction_invariant;
        outcome.membership_filters_built = static_cast<std::uint64_t>(std::ranges::count_if(
          constructed->keys, [](auto const& built) { return built.membership != nullptr; }));
        outcome.zone_map_filters_built   = static_cast<std::uint64_t>(std::ranges::count_if(
          constructed->keys, [](auto const& built) { return built.zone_map != nullptr; }));
        if (end_if_fanout_forbidden()) { return; }
      }
      if (auto* merge = plan.cross_rank_merge()) {
        {
          std::scoped_lock lock(mutex);
          merge_started = true;
        }
        merge_across_ranks(*merge, per_key, stream);
      }
      std::vector<std::size_t> pushed_bindings(plan.admitted_keys().size());
      std::optional<std::chrono::steady_clock::duration> latency;
      auto const counts = fan_out(plan, producers, per_key, pushed_bindings, [&] {
        latency = std::chrono::steady_clock::now() - final_commit;
        nvtx3::mark_in<nvtx_domain>("dynfilter::accum::visible");
      });
      sirius::log::log_noexcept([&] {
        SIRIUS_LOG_INFO(
          "[dynamic_filter_publication_session] constructed filters published (Bloom arrays: {}): "
          "{} filter(s) pushed to {} target(s), {:.1f} ms after the final contribution.",
          !transfer                ? "none"
          : transfer->crossed_host ? "through pinned HOST memory"
                                   : "without pinned HOST memory",
          counts.pushed,
          counts.active_targets,
          latency ? std::chrono::duration<double, std::milli>(*latency).count() : 0.0);
      });
      bool const published = counts.pushed != 0;
      std::scoped_lock lock(mutex);
      outcome.filters_pushed = counts.pushed;
      outcome.bindings_skipped_incompatible_probe += counts.incompatible_probes;
      outcome.accumulation_publications_finished = published ? 1 : 0;
      outcome.accumulation_publications_host_staged =
        published && transfer && transfer->crossed_host ? 1 : 0;
      outcome.accumulation_publications_degraded =
        published && transfer && transfer->degraded ? 1 : 0;
      if (latency) {
        outcome.accumulation_publication_latency_ns = static_cast<std::uint64_t>(
          std::chrono::duration_cast<std::chrono::nanoseconds>(*latency).count());
      }
      for (std::size_t index = 0; index < planned.size(); ++index) {
        auto const key_index = planned[index].admitted_key_index;
        auto const& built    = constructed->keys[index];
        auto const& filters  = per_key[key_index];
        auto const line =
          std::ranges::find(key_lines, key_index, &dynamic_filter_key_line::admitted_key_index);
        if (line == key_lines.end()) { continue; }
        auto& reported = line->outcome;
        if (filters.membership &&
            membership_reaches_a_binding(plan, key_index, filters.membership_domain)) {
          reported.kind = filters.membership_kind;
          reported.size = filters.membership_size;
        }
        reported.zone_map = filters.zone_map && planned[index].zone_map_deliverable;
        reported.pushed   = pushed_bindings[key_index];
        if (built.dropped) {
          reported.reason = *built.dropped;
        } else if (reported.kind != membership_filter_kind::none || reported.zone_map) {
          reported.reason = dynamic_filter_key_reason::PUBLISHED;
        }
      }
      end_attempt(published ? completion::PUBLISHED : completion::SKIPPED);
    } catch (...) {
      // Nothing was pushed: a fan-out cannot fail.
      auto const error = std::current_exception();
      auto const kind  = classify_failure(error);
      {
        std::scoped_lock lock(mutex);
        end_attempt_on_failure(kind);
      }
      // Optional OOM must not escape into gpu_pipeline_task's reschedule handler after the pending
      // publication was consumed. Construction has joined accepted work or raised a fatal cleanup
      // error.
      if (!recoverable(kind)) { std::rethrow_exception(error); }
    }
  }

  /**
   * @brief Ends an owed publication that its task never ran (the query failed before the task
   * returned or was retried). The caller holds the mutex.
   */
  void abandon_pending_publication() noexcept
  {
    if (!std::exchange(pending_publication, std::nullopt).has_value()) { return; }
    if (cancelled) {
      end_attempt(completion::CANCELLED);
    } else if (!accumulation_result) {
      end_attempt(completion::SKIPPED, attempt_counters::abandoned);
    } else {
      end_attempt(completion::SKIPPED);
    }
  }

  std::mutex mutex;
  dynamic_filter_publish_plan plan;
  dynamic_filter_stats* stats;
  std::vector<sirius_dynamic_filter_set::producer> producers;
  std::vector<std::shared_ptr<sirius_dynamic_filter_set>> channels;
  // Holds a value from the start of an accumulation on.
  std::optional<complete_build_inventory> inventory;
  std::vector<bool> claimed;  // One entry per inventory batch, in inventory order
  std::optional<build_filter_construction> construction;
  dynamic_filter_stats_snapshot outcome;  // The accumulation's counts, recorded when it settles
  std::optional<completion> accumulation_result;
  std::chrono::steady_clock::time_point final_commit{};
  std::size_t active_operations = 0;
  // The ID of the batch whose contribution completed the inventory, while its task's publication is
  // owed and has not run.
  std::optional<std::uint64_t> pending_publication;
  std::vector<dynamic_filter_key_line> key_lines;  ///< One per admitted key with a binding, moved
                                                   ///< out when the session becomes terminal
  dynamic_filter_join_identity identity;
  std::string_view ending_counter;  ///< The counter that ended the accumulation attempt, named by
                                    ///< its unpublished key lines
  phase current = phase::OPEN;
  /// Mirrors `current == phase::TERMINAL` for readers that must not take `mutex`.
  std::atomic<bool> terminal{false};
  /// Distributed: this rank has started its part in every key's merge, with filters or without.
  bool merge_started = false;
  bool sealed        = false;
  bool input_closed  = false;
  bool cancelled     = false;
};

//===----------------------------------------------------------------------===//
// dynamic_filter_publication_session
//===----------------------------------------------------------------------===//
void dynamic_filter_publication_session::decline_task_input() noexcept
{
  auto& operation = *_state;
  bool declined   = false;
  {
    std::scoped_lock lock(operation.mutex);
    if (operation.current == state::phase::COLLECTING && !operation.accumulation_result) {
      operation.end_attempt(completion::SKIPPED, attempt_counters::skipped_inventory);
      declined = true;
    }
  }
  if (declined) {
    sirius::log::log_noexcept([] {
      SIRIUS_LOG_INFO(
        "[dynamic_filter_publication_session] construction declined: a task input is not exactly "
        "one certified batch.");
    });
  }
  operation.settle().dispatch();
}

void dynamic_filter_publication_session::release_retired_storage() noexcept
{
  auto& operation = *_state;
  std::optional<build_filter_construction> released;
  {
    std::scoped_lock lock(operation.mutex);
    if (operation.current == state::phase::TERMINAL && operation.active_operations == 0 &&
        operation.construction && operation.construction->releasable_here()) {
      released = std::move(operation.construction);
      operation.construction.reset();
    }
  }
}

void dynamic_filter_publication_session::finalize_input() noexcept
{
  finish_input();
  release_retired_storage();
}

dynamic_filter_publication_session::dynamic_filter_publication_session(
  dynamic_filter_publish_plan plan, dynamic_filter_stats* stats)
  : _state(std::make_unique<state>(std::move(plan), stats))
{
}

dynamic_filter_publication_session::~dynamic_filter_publication_session() { cancel(); }

dynamic_filter_publish_plan const& dynamic_filter_publication_session::plan() const noexcept
{
  return _state->plan;
}

void dynamic_filter_publication_session::restrict_replicas_to(
  std::vector<int> const& admitted_gpu_ids)
{
  auto& operation = *_state;
  post_unlock_actions actions;
  {
    std::scoped_lock lock(operation.mutex);
    if (operation.sealed) {
      throw std::logic_error(
        "[dynamic_filter_publication_session::restrict_replicas_to] replica placement cannot "
        "change during execution");
    }
    operation.plan.restrict_replicas_to(admitted_gpu_ids);
    if (!operation.plan.enabled()) {
      // A disabled plan has no targets, so no key has a binding that a line could describe.
      operation.key_lines.clear();
      actions.append(operation.complete(completion::SKIPPED));
    }
  }
  std::move(actions).dispatch();
}

void dynamic_filter_publication_session::set_join_identity(
  dynamic_filter_join_identity identity) noexcept
{
  std::scoped_lock lock(_state->mutex);
  _state->identity = identity;
}

void dynamic_filter_publication_session::set_cross_rank_merge(
  std::shared_ptr<cross_rank_filter_merge> merge, dynamic_filter_publication_policy policy)
{
  std::scoped_lock lock(_state->mutex);
  if (_state->sealed) {
    throw std::logic_error(
      "[dynamic_filter_publication_session::set_cross_rank_merge] the plan cannot change during "
      "execution");
  }
  _state->plan.set_cross_rank_merge(std::move(merge), policy);
}

void dynamic_filter_publication_session::seal_plan() noexcept
{
  std::scoped_lock lock(_state->mutex);
  _state->seal();
}

void dynamic_filter_publication_session::decline(construction_decline reason) noexcept
{
  auto& operation = *_state;
  post_unlock_actions actions;
  bool leave_merge = false;
  {
    std::scoped_lock lock(operation.mutex);
    if (operation.current != state::phase::OPEN) { return; }
    operation.seal();
    dynamic_filter_stats_snapshot declined;
    declined.*decline_counter(reason) = 1;
    operation.record(declined);
    operation.set_key_lines(
      {.reason = dynamic_filter_key_reason::DECLINED, .reason_detail = to_string(reason)});
    actions.append(operation.complete(completion::SKIPPED));
    leave_merge =
      operation.plan.cross_rank_merge() != nullptr && !std::exchange(operation.merge_started, true);
  }
  // The other ranks wait on this rank's share of each key's merge, which it ended without.
  if (leave_merge) { merge_without_filters(operation.plan); }
  std::move(actions).dispatch();
}

bool dynamic_filter_publication_session::begin(complete_build_inventory inventory)
{
  auto& operation = *_state;
  nvtx_scoped_range range{"dynfilter::construction::begin"};
  {
    std::scoped_lock lock(operation.mutex);
    if (operation.current != state::phase::OPEN || operation.input_closed) { return false; }
    // Replica placement is final from here on, so the plan can be read without the mutex.
    operation.seal();
  }
  auto const& plan     = operation.plan;
  auto const& replicas = plan.replica_spaces();
  // Ends the attempt at once: no task contributes to it.
  auto const end_now = [&](dynamic_filter_stats_snapshot const& counts,
                           std::span<dynamic_filter_key_line const> lines,
                           completion result) noexcept {
    post_unlock_actions actions;
    bool leave_merge = false;
    {
      std::scoped_lock lock(operation.mutex);
      operation.record(counts);
      if (operation.current != state::phase::OPEN) { return; }
      if (operation.stats) {
        operation.stats->publication_attempts.fetch_add(1, std::memory_order_relaxed);
      }
      for (auto const& decided : lines) {
        auto const line = std::ranges::find(operation.key_lines,
                                            decided.admitted_key_index,
                                            &dynamic_filter_key_line::admitted_key_index);
        if (line != operation.key_lines.end()) { line->outcome = decided.outcome; }
      }
      actions.append(operation.complete(result, true));
      leave_merge =
        plan.cross_rank_merge() != nullptr && !std::exchange(operation.merge_started, true);
    }
    // The other ranks wait on this rank's share of each key's merge, which it ended without.
    if (leave_merge) { merge_without_filters(plan); }
    std::move(actions).dispatch();
  };
  construction_plan planned;
  try {
    // A key whose membership filter no Consumer would select over what its Channels already hold
    // is planned without it; the Channels are read here, before any lease is taken.
    auto bindings = binding_facts_of(plan);
    read_published_filters(plan, bindings);
    planned = plan_construction(inventory.facts(),
                                plan.admitted_keys(),
                                bindings,
                                {.l2_bytes                  = device_l2_cache_bytes(replicas),
                                 .inlist_max_l2_fraction    = plan.inlist_max_l2_fraction(),
                                 .emit_zone_map_filters     = plan.emit_zone_map_filters(),
                                 .domain_coverage_threshold = plan.domain_coverage_threshold(),
                                 .max_bloom_bytes_per_gpu   = plan.max_bloom_bytes_per_gpu(),
                                 .bloom_only                = plan.policy().bloom_only,
                                 .fixed_bloom_keys          = plan.policy().fixed_bloom_keys,
                                 .decode_membership_cap     = plan.decode_membership_cap()});
    // An empty build publishes nothing, so no filter is planned for it, unless a cross-rank merge
    // waits on this process's part
    // (`dynamic_filter_publication_policy::publish_when_empty_or_drained`).
    if (planned.keys.empty() ||
        (inventory.total_rows() == 0 && !plan.policy().publish_when_empty_or_drained)) {
      end_now(planned.selection, planned.outcomes, completion::SKIPPED);
      return false;
    }
    auto const end_admission = [&] {
      auto counts                            = planned.selection;
      counts.accumulations_skipped_admission = 1;
      for (auto& line : planned.outcomes) {
        if (line.outcome.reason != dynamic_filter_key_reason::NOT_CONSTRUCTED) { continue; }
        line.outcome.reason        = dynamic_filter_key_reason::ATTEMPT_SKIP;
        line.outcome.reason_detail = attempt_counters::skipped_admission.name;
      }
      end_now(counts, planned.outcomes, completion::SKIPPED);
    };
    if (replicas.empty()) {
      end_admission();
      return false;
    }
    // Leases are taken outside the mutex; the construction is installed only if nothing closed the
    // session meanwhile.
    auto created = build_filter_construction::try_create(planned, inventory, replicas);
    if (!created) {
      SIRIUS_LOG_DEBUG(
        "[dynamic_filter_publication_session] construction skipped: an accumulator lease was "
        "refused.");
      end_admission();
      return false;
    }
    auto const expected = inventory.batches().size();
    auto const keys     = planned.keys.size();
    {
      std::scoped_lock lock(operation.mutex);
      if (operation.current != state::phase::OPEN || operation.input_closed) {
        return false;  // `created` is released here, on the untracked creator thread.
      }
      // Planned keys' lines stay unconstructed until publication or the attempt's end.
      for (auto const& decided : planned.outcomes) {
        auto const line = std::ranges::find(operation.key_lines,
                                            decided.admitted_key_index,
                                            &dynamic_filter_key_line::admitted_key_index);
        if (line != operation.key_lines.end()) { line->outcome = decided.outcome; }
      }
      // Start counters are visible at once; the attempt's outcome is recorded when it settles.
      auto counts                                = planned.selection;
      counts.accumulations_started               = 1;
      counts.accumulation_expected_contributions = expected;
      operation.record(counts);
      operation.claimed.assign(expected, false);
      operation.inventory.emplace(std::move(inventory));
      operation.construction = std::move(created);
      operation.current      = state::phase::COLLECTING;
      if (operation.stats) {
        operation.stats->publication_attempts.fetch_add(1, std::memory_order_relaxed);
      }
    }
    sirius::log::log_noexcept([&] {
      SIRIUS_LOG_INFO(
        "[dynamic_filter_publication_session] construction started: {} key(s), {} batch(es) on {} "
        "GPU(s).",
        keys,
        expected,
        replicas.size());
    });
    return true;
  } catch (...) {
    auto const error = std::current_exception();
    auto const kind  = classify_failure(error);
    auto counts      = planned.selection;
    count_failure(counts, kind);
    for (auto& line : planned.outcomes) {
      if (line.outcome.reason != dynamic_filter_key_reason::NOT_CONSTRUCTED) { continue; }
      line.outcome.reason        = recoverable(kind) ? dynamic_filter_key_reason::ATTEMPT_SKIP
                                                     : dynamic_filter_key_reason::ATTEMPT_FAIL;
      line.outcome.reason_detail = failure_counter_name(kind);
    }
    end_now(counts, planned.outcomes, recoverable(kind) ? completion::SKIPPED : completion::FAILED);
    if (!recoverable(kind)) { std::rethrow_exception(error); }
    return false;
  }
}

std::size_t dynamic_filter_publication_session::task_scratch_bound() const noexcept
{
  std::scoped_lock lock(_state->mutex);
  auto const& operation = *_state;
  // An ended attempt keeps its construction until the site finalizes, but no later task uses it.
  if (!operation.construction || operation.accumulation_result) { return 0; }
  return memory::saturating_add(operation.construction->task_scratch_bytes(),
                                operation.construction->root_construction_bytes());
}

bool dynamic_filter_publication_session::terminal() const noexcept
{
  return _state->terminal.load(std::memory_order_acquire);
}

void dynamic_filter_publication_session::contribute(std::uint64_t original_id,
                                                    cucascade::read_only_data_batch const& source,
                                                    ::cuda::stream_ref stream)
{
  auto& operation = *_state;
  state::active_operation active{operation};
  try {
    auto const* gpu   = dynamic_cast<cucascade::gpu_table_representation const*>(source.get_data());
    auto const* space = source.get_memory_space();
    std::optional<cudf::table_view> view;
    std::optional<build_filter_construction::contribution_ticket> ticket;
    {
      std::scoped_lock lock(operation.mutex);
      if (!operation.inventory) { return; }
      auto const* entry = operation.inventory->find(original_id);
      auto const index  = entry != nullptr
                            ? static_cast<std::size_t>(entry - operation.inventory->batches().data())
                            : 0;
      // Retry identity precedes representation validation: a completed batch can have been
      // spilled or cloned since its first contribution.
      if (entry != nullptr && operation.claimed[index]) {
        if (operation.current != state::phase::TERMINAL) {
          ++operation.outcome.accumulation_duplicate_contributions;
        } else if (operation.stats) {
          operation.stats->accumulation_duplicate_contributions.fetch_add(
            1, std::memory_order_relaxed);
        }
        return;
      }
      // While collecting, a closed input or cancellation has already ended the attempt.
      if (operation.current != state::phase::COLLECTING || operation.accumulation_result) {
        return;
      }
      if (operation.end_if_channels_closed()) { return; }
      // Built only after the retry and phase checks: a duplicate must not allocate on the host.
      if (gpu != nullptr) { view.emplace(gpu->get_table_view()); }
      // A late batch without rows is not in the inventory and adds no key.
      if (entry == nullptr && view && view->num_rows() == 0) { return; }
      if (entry != nullptr) { operation.claimed[index] = true; }
      // The claim must match what the inventory recorded for the batch: rows, carriers, and null
      // counts. `reserve` checks them and assigns the batch's slices and bound slot.
      if (entry != nullptr && view && space != nullptr &&
          space->get_tier() == cucascade::memory::Tier::GPU) {
        ticket = operation.construction->reserve(
          index, rmm::cuda_device_id{space->get_device_id()}, batch_key_facts::of(*view));
      }
      if (!ticket) {
        operation.end_attempt(completion::SKIPPED, attempt_counters::skipped_inventory);
        return;
      }
      ++operation.active_operations;
      active.claimed = true;
    }
    if (!operation.construction->contribute(
          *ticket, *view, stream, space->get_default_allocator())) {
      operation.skip_locked(attempt_counters::skipped_admission);
      return;
    }
    std::scoped_lock lock(operation.mutex);
    if (++operation.outcome.accumulation_completed_contributions == operation.claimed.size() &&
        !operation.accumulation_result) {
      operation.current             = state::phase::PUBLISHING;
      operation.pending_publication = original_id;
      operation.final_commit        = std::chrono::steady_clock::now();
      nvtx3::mark_in<nvtx_domain>("dynfilter::accum::final_commit");
    }
  } catch (...) {
    auto const error = std::current_exception();
    auto const kind  = classify_failure(error);
    {
      std::scoped_lock lock(operation.mutex);
      operation.end_attempt_on_failure(kind);
    }
    if (!recoverable(kind)) { std::rethrow_exception(error); }
  }
}

void dynamic_filter_publication_session::publish_if_final(
  std::uint64_t original_id,
  cucascade::memory::memory_space const& task_space,
  ::cuda::stream_ref stream)
{
  auto& operation = *_state;
  state::active_operation active{operation};
  {
    std::scoped_lock lock(operation.mutex);
    if (operation.pending_publication != original_id || operation.accumulation_result) { return; }
    operation.pending_publication.reset();
    ++operation.active_operations;
    active.claimed = true;
  }
  operation.publish(task_space, stream);
}

namespace {

/**
 * @brief Hands every admitted key's membership filter to @p merge and takes back the merged ones.
 */
void merge_across_ranks(cross_rank_filter_merge& merge,
                        std::vector<key_filters>& per_key,
                        ::cuda::stream_ref stream)
{
  std::vector<std::shared_ptr<sirius_dynamic_filter>> membership;
  membership.reserve(per_key.size());
  for (auto& key : per_key) {
    membership.push_back(std::move(key.membership));
  }
  merge.merge(membership, stream);
  for (std::size_t k = 0; k < per_key.size(); ++k) {
    per_key[k].membership = std::move(membership[k]);
  }
}

/// Distributed: this rank's share of every key's merge when it publishes nothing, so the other
/// ranks drop each key's filter at once instead of at the merge timeout.
///
/// Without waiting for the other ranks, since this rank keeps nothing from the merge: the caller
/// finalizes a pipeline, and may be the exchange's engine thread delivering an end of stream, which
/// a waiting merge would itself need to move its messages.
void merge_without_filters(dynamic_filter_publish_plan const& plan) noexcept
{
  if (auto* merge = plan.cross_rank_merge()) { merge->leave(); }
}

}  // namespace

void dynamic_filter_publication_session::finish_input() noexcept
{
  auto& operation = *_state;
  bool merge      = false;
  post_unlock_actions actions;
  {
    std::scoped_lock lock(operation.mutex);
    operation.seal();
    operation.input_closed = true;
    if (operation.current == state::phase::OPEN) {
      merge = operation.plan.enabled() && operation.plan.cross_rank_merge() != nullptr;
      if (merge) {
        operation.current = state::phase::PUBLISHING;
      } else {
        actions.append(operation.complete(completion::SKIPPED));
      }
    } else if (operation.current == state::phase::COLLECTING && !operation.accumulation_result) {
      operation.end_attempt(completion::SKIPPED, attempt_counters::incomplete);
    }
    operation.abandon_pending_publication();
  }
  if (merge) {
    // Every other rank waits on this rank's share of each key's merge. This rank never saw a whole
    // build, so it may hold keys: it sends no filter, never an empty one.
    merge_without_filters(operation.plan);
    std::scoped_lock lock(operation.mutex);
    actions.append(operation.complete(completion::SKIPPED));
  }
  actions.append(operation.settle());
  std::move(actions).dispatch();
}

void dynamic_filter_publication_session::cancel() noexcept
{
  auto& operation = *_state;
  post_unlock_actions actions;
  {
    std::scoped_lock lock(operation.mutex);
    operation.input_closed = true;
    operation.cancelled    = true;
    if (operation.current == state::phase::OPEN) {
      actions.append(operation.complete(completion::CANCELLED));
    } else if (operation.current == state::phase::COLLECTING) {
      operation.end_attempt(completion::CANCELLED);
    }
    operation.abandon_pending_publication();
  }
  actions.append(operation.settle());
  std::move(actions).dispatch();
}

}  // namespace sirius::op
