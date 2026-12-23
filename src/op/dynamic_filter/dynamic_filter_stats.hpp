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

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace sirius::op {

/**
 * @brief The dynamic-filter publication and application counters, each held as a @p Counter
 *
 * `dynamic_filter_stats` holds them as atomics for the lifetime of a connection.
 * `dynamic_filter_stats_snapshot` holds plain values, both for a copy of those atomics and for the
 * counts that one publication attempt adds to them (`dynamic_filter_publication_outcome`).
 * `dynamic_filter_counter_fields` lists every field once for both conversions.
 *
 * Planning, publication, and application counters:
 *   - @c producers_enabled counts plan construction, not execution.
 *   - @c expected_targets_unbound counts scans that a join took as its only build evidence because
 *     a join above was expected to filter them, and to which no join then bound a filter.
 *   - @c keys_skipped_unreduced_build counts keys such a join did not publish because its build
 *     arrived about as large as that scan.
 *   - @c publication_attempts is incremented on each claim along with exactly one of
 *     `publications_finished`, `publications_failed`, or
 *     `publications_skipped_source_not_resident`; a source skip may reopen the claim window.
 *   - @c publications_skipped_build_not_whole is counted once per join rather than once per
 *     delivery.
 *   - @c bindings_skipped_incompatible_probe counts bindings whose recorded probe type no
 *     membership adapter can read, which would decline every batch.
 *   - @c applications_skipped_other_device counts batches a
 *     `sirius::op::scan::dynamic_filter_consumer` passed through unfiltered because the batch or
 *     its prepared program belongs to a device other than the current one.
 *
 * Cached placement counters describe successful complete scan payloads, not attempted invocations.
 * Each such scan counts at most one of `cached_placements`, a decline, or
 * `cached_bypassed_transfer`:
 *   - @c cached_declined_no_membership counts scans whose checkpoint ran no membership step: the
 *     batch was empty, the gate was inactive, no published filter could probe it, or every probe
 *     declined, even when a static residual still selected the rows.
 *   - @c cached_payload_bytes counts a placement's selected table before normalization, excluding
 *     its separately counted position selection.
 *
 * Accumulation counters:
 *   - @c accumulations_started counts attempts that allocated their partial arrays.
 *   - @c accumulations_skipped_inventory counts builds declined for invalid input shape, empty
 *     ledger, or inconsistent inventory, plus attempts ended during contribution because a task
 *     input could not be matched to exactly one certified batch.
 *   - @c accumulations_declined_pipeline_barrier counts builds declined because the input port uses
 *     a `PIPELINE` barrier (including direct `ORDER BY` input).
 *   - @c accumulations_declined_port_directive counts builds declined because the operator carries
 *     a late-materialization port directive.
 *   - @c accumulations_declined_unreadable_arrival counts builds declined because an arriving batch
 *     could not be read immediately, was not a plain GPU table (including ordinary host or disk
 *     arrivals), carried invalid metadata, or failed metadata capture.
 *   - @c accumulations_declined_compressed_arrival counts builds declined because an arriving batch
 *     carried a recognized compressed representation.
 *   - @c accumulations_skipped_admission counts allocation or admission refusals before any filter
 *     is published, including initialization leases, publication workspace, and a contribution or
 *     publication GPU without an admitted partial.
 *   - @c accumulations_skipped_error counts unexpected or fatal failures before they propagate.
 *   - @c accumulations_skipped_transient counts retryable kernel-launch errors.
 *   - @c accumulations_incomplete counts inputs that closed before every batch contributed.
 *   - @c accumulations_abandoned counts publications owed by a task that never ran them before
 *     input closed in an uncancelled session.
 *   - @c accumulation_publications_finished counts fan-outs that pushed at least one filter.
 *   - @c accumulation_publications_host_staged counts those whose Bloom arrays crossed pinned HOST
 *     memory (across separate islands or after refused device scratch degraded an island onto the
 *     host).
 *   - @c accumulation_publications_degraded counts those whose Bloom transfer was refused workspace
 *     and used the host in place of device-to-device copies, or fewer chunks in flight.
 *   - @c accumulation_storage_leaks counts partial storage deliberately leaked because GPU work
 *     might still use it after a failed host join.
 *   - @c accumulation_publication_latency_ns sums the time from final contribution to first push
 *     for every attempt that published a filter.
 */
template <typename Counter>
struct dynamic_filter_counters {
  Counter accumulations_started{};
  Counter accumulation_expected_contributions{};
  Counter accumulation_completed_contributions{};
  Counter accumulation_duplicate_contributions{};
  Counter accumulations_skipped_inventory{};
  Counter accumulations_declined_pipeline_barrier{};
  Counter accumulations_declined_port_directive{};
  Counter accumulations_declined_unreadable_arrival{};
  Counter accumulations_declined_compressed_arrival{};
  Counter accumulations_skipped_admission{};
  Counter accumulations_skipped_error{};
  Counter accumulations_skipped_transient{};
  Counter accumulations_incomplete{};
  Counter accumulations_abandoned{};
  Counter accumulation_storage_leaks{};
  Counter accumulation_publications_finished{};
  Counter accumulation_publications_host_staged{};
  Counter accumulation_publications_degraded{};
  Counter accumulation_publication_latency_ns{};
  Counter keys_skipped_bloom_size_gate{};
  Counter keys_skipped_bloom_unsupported{};
  Counter producers_enabled{};
  Counter expected_targets_unbound{};

  Counter keys_considered{};
  Counter keys_with_known_domain{};
  Counter keys_skipped_domain_gate{};
  Counter keys_skipped_unreduced_build{};
  Counter keys_skipped_type_mismatch{};
  Counter keys_build_exceeded_domain{};
  Counter membership_filters_built{};
  Counter zone_map_filters_built{};

  Counter publication_attempts{};
  Counter publications_finished{};
  Counter publications_failed{};
  Counter publications_skipped_source_not_resident{};
  Counter publications_skipped_build_not_whole{};
  Counter publications_skipped_targets_drained{};
  Counter filters_pushed{};

  Counter bindings_skipped_incompatible_probe{};
  Counter applications_skipped_other_device{};
  Counter cached_placements{};
  Counter cached_declined_no_layout{};
  Counter cached_declined_no_membership{};
  Counter cached_bypassed_transfer{};
  Counter cached_disabled{};
  Counter cached_payload_bytes{};
  Counter cached_position_selections{};
};

/**
 * @brief Every field of `dynamic_filter_counters<Counter>`, in declaration order
 */
template <typename Counter>
inline constexpr std::array dynamic_filter_counter_fields{
  &dynamic_filter_counters<Counter>::accumulations_started,
  &dynamic_filter_counters<Counter>::accumulation_expected_contributions,
  &dynamic_filter_counters<Counter>::accumulation_completed_contributions,
  &dynamic_filter_counters<Counter>::accumulation_duplicate_contributions,
  &dynamic_filter_counters<Counter>::accumulations_skipped_inventory,
  &dynamic_filter_counters<Counter>::accumulations_declined_pipeline_barrier,
  &dynamic_filter_counters<Counter>::accumulations_declined_port_directive,
  &dynamic_filter_counters<Counter>::accumulations_declined_unreadable_arrival,
  &dynamic_filter_counters<Counter>::accumulations_declined_compressed_arrival,
  &dynamic_filter_counters<Counter>::accumulations_skipped_admission,
  &dynamic_filter_counters<Counter>::accumulations_skipped_error,
  &dynamic_filter_counters<Counter>::accumulations_skipped_transient,
  &dynamic_filter_counters<Counter>::accumulations_incomplete,
  &dynamic_filter_counters<Counter>::accumulations_abandoned,
  &dynamic_filter_counters<Counter>::accumulation_storage_leaks,
  &dynamic_filter_counters<Counter>::accumulation_publications_finished,
  &dynamic_filter_counters<Counter>::accumulation_publications_host_staged,
  &dynamic_filter_counters<Counter>::accumulation_publications_degraded,
  &dynamic_filter_counters<Counter>::accumulation_publication_latency_ns,
  &dynamic_filter_counters<Counter>::keys_skipped_bloom_size_gate,
  &dynamic_filter_counters<Counter>::keys_skipped_bloom_unsupported,
  &dynamic_filter_counters<Counter>::producers_enabled,
  &dynamic_filter_counters<Counter>::expected_targets_unbound,
  &dynamic_filter_counters<Counter>::keys_considered,
  &dynamic_filter_counters<Counter>::keys_with_known_domain,
  &dynamic_filter_counters<Counter>::keys_skipped_domain_gate,
  &dynamic_filter_counters<Counter>::keys_skipped_unreduced_build,
  &dynamic_filter_counters<Counter>::keys_skipped_type_mismatch,
  &dynamic_filter_counters<Counter>::keys_build_exceeded_domain,
  &dynamic_filter_counters<Counter>::membership_filters_built,
  &dynamic_filter_counters<Counter>::zone_map_filters_built,
  &dynamic_filter_counters<Counter>::publication_attempts,
  &dynamic_filter_counters<Counter>::publications_finished,
  &dynamic_filter_counters<Counter>::publications_failed,
  &dynamic_filter_counters<Counter>::publications_skipped_source_not_resident,
  &dynamic_filter_counters<Counter>::publications_skipped_build_not_whole,
  &dynamic_filter_counters<Counter>::publications_skipped_targets_drained,
  &dynamic_filter_counters<Counter>::filters_pushed,
  &dynamic_filter_counters<Counter>::bindings_skipped_incompatible_probe,
  &dynamic_filter_counters<Counter>::applications_skipped_other_device,
  &dynamic_filter_counters<Counter>::cached_placements,
  &dynamic_filter_counters<Counter>::cached_declined_no_layout,
  &dynamic_filter_counters<Counter>::cached_declined_no_membership,
  &dynamic_filter_counters<Counter>::cached_bypassed_transfer,
  &dynamic_filter_counters<Counter>::cached_disabled,
  &dynamic_filter_counters<Counter>::cached_payload_bytes,
  &dynamic_filter_counters<Counter>::cached_position_selections};

static_assert(sizeof(dynamic_filter_counters<std::uint64_t>) ==
                dynamic_filter_counter_fields<std::uint64_t>.size() * sizeof(std::uint64_t),
              "dynamic_filter_counter_fields must list every counter");

/**
 * @brief Relaxed, copyable snapshot of `dynamic_filter_stats`, or the counts one publication adds
 *
 * Individual fields are coherent; cross-field identities require no concurrent updates.
 */
using dynamic_filter_stats_snapshot = dynamic_filter_counters<std::uint64_t>;

/**
 * @brief Connection-lifetime dynamic-filter counters owned by `SiriusContext`
 */
struct dynamic_filter_stats final : dynamic_filter_counters<std::atomic<std::uint64_t>> {
  /**
   * @brief Loads every counter; the loads are relaxed and are not atomic across fields.
   */
  [[nodiscard]] dynamic_filter_stats_snapshot snapshot() const noexcept
  {
    dynamic_filter_stats_snapshot result;
    for (std::size_t index = 0; index < shared_fields.size(); ++index) {
      result.*plain_fields[index] = (this->*shared_fields[index]).load(std::memory_order_relaxed);
    }
    return result;
  }

  /**
   * @brief Adds every nonzero counter of @p delta with relaxed increments.
   */
  void add(dynamic_filter_stats_snapshot const& delta) noexcept
  {
    for (std::size_t index = 0; index < shared_fields.size(); ++index) {
      if (auto const value = delta.*plain_fields[index]; value != 0) {
        (this->*shared_fields[index]).fetch_add(value, std::memory_order_relaxed);
      }
    }
  }

  /**
   * @brief Resets every counter to zero with relaxed stores.
   */
  void reset() noexcept
  {
    for (auto const field : shared_fields) {
      (this->*field).store(0, std::memory_order_relaxed);
    }
  }

 private:
  static constexpr auto const& shared_fields =
    dynamic_filter_counter_fields<std::atomic<std::uint64_t>>;
  static constexpr auto const& plain_fields = dynamic_filter_counter_fields<std::uint64_t>;
};

}  // namespace sirius::op
