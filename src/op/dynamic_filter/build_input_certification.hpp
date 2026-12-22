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
 * @file build_input_certification.hpp
 * @brief Shared pre-claim build-input certification policy, decline-counter mapping, and
 *        accumulation decision helpers for dynamic-filter producers.
 *
 * Module interactions:
 * - @c sirius::op::hash_join_partition_observer (observing @c sirius_physical_partition) and
 *   @c sirius::op::sirius_physical_build_filter both call @c record_build_input_arrival when a
 *   Data Batch is pushed onto an input port and @c decide_build_input_accumulation before a
 *   Pipeline Task claims the first Data Batch from the input Data Repository.
 * - @c certify_build_input inspects @c sirius_physical_operator input ports, delegates pure policy
 *   evaluation to @c evaluate_build_input_ports, and calls @c build_arrival_ledger::certify once
 *   the producing @c sirius_pipeline has finished.
 * - @c decide_build_input_accumulation hands a certified @c complete_build_inventory to
 *   @c dynamic_filter_publication_session::try_begin_accumulation, or records a refusal through
 *   @c dynamic_filter_publication_session::record_certification_decline using the central
 *   @c build_input_decline_reason mapping in @c certification_decline_info.
 */

#pragma once

#include "op/dynamic_filter/complete_build_inventory.hpp"
#include "op/dynamic_filter/dynamic_filter_stats.hpp"
#include "op/sirius_physical_operator.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <variant>

namespace cucascade {
class data_batch;
}  // namespace cucascade

namespace sirius::op {

class dynamic_filter_publication_session;

/**
 * @brief Every @c build_input_decline_reason value, in declaration order.
 */
inline constexpr std::array all_build_input_decline_reasons{
  build_input_decline_reason::INPUT_SHAPE,
  build_input_decline_reason::PIPELINE_BARRIER,
  build_input_decline_reason::PORT_DIRECTIVE,
  build_input_decline_reason::UNREADABLE_ARRIVAL,
  build_input_decline_reason::COMPRESSED_ARRIVAL,
  build_input_decline_reason::INCOMPLETE_INVENTORY};

/**
 * @brief Counter field and diagnostic phrase associated with one @c build_input_decline_reason.
 */
struct build_input_decline_info {
  std::uint64_t dynamic_filter_stats_snapshot::* counter;  ///< Target counter in
                                                           ///< @c dynamic_filter_stats_snapshot
  std::string_view description;  ///< Static diagnostic text logged when this decline occurs
};

/**
 * @brief Returns the counter field and diagnostic text mapped from @p reason.
 *
 * Centralizes how @c dynamic_filter_publication_session::record_certification_decline and
 * @c decide_build_input_accumulation attribute and log certification declines.
 *
 * @param[in] reason Certification decline reason to look up
 * @return @c build_input_decline_info holding the @c dynamic_filter_stats_snapshot counter pointer
 *         and diagnostic phrase for @p reason
 */
[[nodiscard]] constexpr build_input_decline_info certification_decline_info(
  build_input_decline_reason reason) noexcept
{
  switch (reason) {
    case build_input_decline_reason::INPUT_SHAPE:
      return {&dynamic_filter_stats_snapshot::accumulations_skipped_inventory,
              "the build input is not a single-partition FULL default port with a source pipeline"};
    case build_input_decline_reason::PIPELINE_BARRIER:
      return {&dynamic_filter_stats_snapshot::accumulations_declined_pipeline_barrier,
              "the build input uses a PIPELINE barrier"};
    case build_input_decline_reason::PORT_DIRECTIVE:
      return {&dynamic_filter_stats_snapshot::accumulations_declined_port_directive,
              "the build input has a late-materialization port directive"};
    case build_input_decline_reason::UNREADABLE_ARRIVAL:
      return {&dynamic_filter_stats_snapshot::accumulations_declined_unreadable_arrival,
              "an arriving build batch was unreadable or not a plain GPU table"};
    case build_input_decline_reason::COMPRESSED_ARRIVAL:
      return {&dynamic_filter_stats_snapshot::accumulations_declined_compressed_arrival,
              "an arriving build batch carried a compressed representation"};
    case build_input_decline_reason::INCOMPLETE_INVENTORY:
      return {&dynamic_filter_stats_snapshot::accumulations_skipped_inventory,
              "the arrival ledger did not certify a complete build inventory"};
  }
  return {&dynamic_filter_stats_snapshot::accumulations_skipped_inventory,
          "the build input could not be certified"};
}

/**
 * @brief Returns the @c dynamic_filter_stats_snapshot counter member mapped from @p reason.
 *
 * @param[in] reason Certification decline reason to map
 * @return Pointer-to-member for the counter in @c dynamic_filter_stats_snapshot attributed to
 *         @p reason
 */
[[nodiscard]] constexpr std::uint64_t dynamic_filter_stats_snapshot::*
certification_decline_counter(build_input_decline_reason reason) noexcept
{
  return certification_decline_info(reason).counter;
}

/**
 * @brief Increments the counter in @p counts corresponding to @p reason.
 *
 * @param[in,out] counts Statistics snapshot whose mapped decline counter is incremented by one
 * @param[in]     reason Certification decline reason to attribute
 */
constexpr void record_certification_decline(dynamic_filter_stats_snapshot& counts,
                                            build_input_decline_reason reason) noexcept
{
  ++(counts.*certification_decline_counter(reason));
}

/**
 * @brief Returns the static diagnostic phrase describing @p reason.
 *
 * @param[in] reason Certification decline reason to describe
 * @return Null-terminated static diagnostic view suitable for INFO logging
 */
[[nodiscard]] constexpr std::string_view describe_build_input_decline(
  build_input_decline_reason reason) noexcept
{
  return certification_decline_info(reason).description;
}

/**
 * @brief Pure host facts gathered from a @c sirius_physical_operator's input ports before any
 *        Data Batch is claimed.
 *
 * Only ports attached to a non-null Data Repository contribute to @c data_port_count.
 * @c repository_partitions belongs to that input Data Repository independently of any downstream
 * join output partition layout.
 */
struct build_input_port_facts {
  std::size_t data_port_count{0};  ///< Number of input ports carrying a non-null Data Repository
  bool single_port_is_default{false};    ///< @c true iff the sole data-bearing port is `"default"`
  std::size_t repository_partitions{0};  ///< Partition count of the sole input Data Repository
  std::optional<MemoryBarrierType> barrier;  ///< Barrier of the sole data-bearing port, if present
  bool has_source_pipeline{false};  ///< @c true iff the sole data-bearing port has a source
                                    ///< @c sirius_pipeline
  bool has_port_directive{false};   ///< @c true iff the operator has a late-materialization port
                                    ///< directive
  bool source_pipeline_finished{false};  ///< @c true iff the sole source @c sirius_pipeline has
                                         ///< finished

  /**
   * @brief Compares two @c build_input_port_facts values member-by-member.
   *
   * @param[in] other Facts value to compare against
   * @return @c true iff every field compares equal
   */
  [[nodiscard]] bool operator==(build_input_port_facts const& other) const = default;
};

/**
 * @brief Pure port-policy decision returned by @c evaluate_build_input_ports.
 *
 * Represents three mutually exclusive outcomes: waiting for an unfinished source Pipeline
 * (@c pending), ready to check @c build_arrival_ledger against the Data Repository
 * (@c ready_to_certify), or immediately refused with a specific @c build_input_decline_reason
 * (@c declined).
 */
class build_input_port_decision final {
 public:
  /**
   * @brief Constructs a pending decision indicating the source @c sirius_pipeline is still running.
   *
   * @return Pending @c build_input_port_decision
   */
  [[nodiscard]] static constexpr build_input_port_decision pending() noexcept
  {
    return build_input_port_decision{pending_tag{}};
  }

  /**
   * @brief Constructs a decision authorizing @c certify_build_input to certify
   *        @c build_arrival_ledger.
   *
   * @return Ready-to-certify @c build_input_port_decision
   */
  [[nodiscard]] static constexpr build_input_port_decision ready_to_certify() noexcept
  {
    return build_input_port_decision{ready_tag{}};
  }

  /**
   * @brief Constructs a declined decision carrying @p decline_reason.
   *
   * @param[in] decline_reason Specific reason why the port configuration cannot certify
   * @return Declined @c build_input_port_decision
   */
  [[nodiscard]] static constexpr build_input_port_decision declined(
    build_input_decline_reason decline_reason) noexcept
  {
    return build_input_port_decision{decline_reason};
  }

  /**
   * @brief Reports whether this decision defers until the source @c sirius_pipeline finishes.
   *
   * @return @c true if pending, @c false otherwise
   */
  [[nodiscard]] constexpr bool is_pending() const noexcept
  {
    return std::holds_alternative<pending_tag>(_value);
  }

  /**
   * @brief Reports whether port checks passed and @c build_arrival_ledger may be certified.
   *
   * @return @c true if ready to certify, @c false otherwise
   */
  [[nodiscard]] constexpr bool is_ready_to_certify() const noexcept
  {
    return std::holds_alternative<ready_tag>(_value);
  }

  /**
   * @brief Reports whether port checks declined certification.
   *
   * @return @c true if declined, @c false otherwise
   */
  [[nodiscard]] constexpr bool is_declined() const noexcept
  {
    return std::holds_alternative<build_input_decline_reason>(_value);
  }

  /**
   * @brief Returns the @c build_input_decline_reason carried by a declined decision.
   *
   * @pre @c is_declined() is @c true.
   *
   * @return Specific @c build_input_decline_reason for this refusal
   * @throw std::bad_variant_access if @c is_declined() is @c false
   */
  [[nodiscard]] constexpr build_input_decline_reason decline_reason() const
  {
    return std::get<build_input_decline_reason>(_value);
  }

  /**
   * @brief Compares two @c build_input_port_decision values for equality.
   *
   * @param[in] other Decision value to compare against
   * @return @c true iff both hold the same state and decline reason
   */
  [[nodiscard]] constexpr bool operator==(build_input_port_decision const& other) const = default;

 private:
  struct pending_tag {
    [[nodiscard]] constexpr bool operator==(pending_tag const&) const = default;
  };
  struct ready_tag {
    [[nodiscard]] constexpr bool operator==(ready_tag const&) const = default;
  };

  constexpr explicit build_input_port_decision(pending_tag tag) noexcept : _value(tag) {}
  constexpr explicit build_input_port_decision(ready_tag tag) noexcept : _value(tag) {}
  constexpr explicit build_input_port_decision(build_input_decline_reason reason) noexcept
    : _value(reason)
  {
  }

  std::variant<pending_tag, ready_tag, build_input_decline_reason> _value;
};

/**
 * @brief Evaluates the pre-claim certification policy over @p facts in priority order.
 *
 * Priority order:
 * 1. Other than one data port, a non-default data port, or other than one repository partition ->
 *    decline with @c build_input_decline_reason::INPUT_SHAPE.
 * 2. @c MemoryBarrierType::PIPELINE barrier -> decline with
 *    @c build_input_decline_reason::PIPELINE_BARRIER.
 * 3. Other non-FULL barrier or missing source @c sirius_pipeline -> decline with
 *    @c build_input_decline_reason::INPUT_SHAPE.
 * 4. Non-empty late-materialization port directive -> decline with
 *    @c build_input_decline_reason::PORT_DIRECTIVE.
 * 5. Unfinished source @c sirius_pipeline -> @c build_input_port_decision::pending().
 * 6. Finished FULL source -> @c build_input_port_decision::ready_to_certify().
 *
 * @param[in] facts Host port facts gathered from the build-side @c sirius_physical_operator
 * @return Policy decision for @p facts
 */
[[nodiscard]] constexpr build_input_port_decision evaluate_build_input_ports(
  build_input_port_facts const& facts) noexcept
{
  if (facts.data_port_count != 1 || !facts.single_port_is_default ||
      facts.repository_partitions != 1) {
    return build_input_port_decision::declined(build_input_decline_reason::INPUT_SHAPE);
  }
  if (facts.barrier == MemoryBarrierType::PIPELINE) {
    return build_input_port_decision::declined(build_input_decline_reason::PIPELINE_BARRIER);
  }
  if (facts.barrier != MemoryBarrierType::FULL || !facts.has_source_pipeline) {
    return build_input_port_decision::declined(build_input_decline_reason::INPUT_SHAPE);
  }
  if (facts.has_port_directive) {
    return build_input_port_decision::declined(build_input_decline_reason::PORT_DIRECTIVE);
  }
  if (!facts.source_pipeline_finished) { return build_input_port_decision::pending(); }
  return build_input_port_decision::ready_to_certify();
}

/**
 * @brief Records an arriving @c cucascade::data_batch on @p op into @p ledger when @p port_id is
 *        the @c MemoryBarrierType::FULL `"default"` port.
 *
 * Callers (@c hash_join_partition_observer::on_arrival and
 * @c sirius_physical_build_filter::on_input_batch_pushed) check whether multi-partition
 * accumulation is enabled before calling.
 *
 * @param[in]     op      Operator receiving the pushed Data Batch
 * @param[in]     port_id Destination port identifier passed to @c push_data_batch
 * @param[in]     batch   Arriving Data Batch to inspect nonblockingly
 * @param[in,out] ledger  Site's @c build_arrival_ledger recording build-side arrivals
 * @throw std::logic_error if @p ledger was already certified and @p batch is not immediately
 *                         proven to be a readable zero-row plain GPU table
 */
void record_build_input_arrival(sirius_physical_operator const& op,
                                std::string_view port_id,
                                cucascade::data_batch& batch,
                                build_arrival_ledger& ledger);

/**
 * @brief Evaluates @p op's input ports and certifies @p ledger when a finished FULL source is
 *        ready.
 *
 * Samples the input Data Repository batch count only after observing source @c sirius_pipeline
 * completion and before any Pipeline Task claims input. Pending polls leave @p ledger untouched.
 *
 * @param[in]     op     Build-side operator (@c sirius_physical_partition or
 *                       @c sirius_physical_build_filter)
 * @param[in,out] ledger Site's @c build_arrival_ledger
 * @return @c build_input_certification representing pending, declined, already certified, or
 *         certified with an owned @c complete_build_inventory
 */
[[nodiscard]] build_input_certification certify_build_input(sirius_physical_operator const& op,
                                                            build_arrival_ledger& ledger);

/**
 * @brief Pre-claim accumulation decision returned by @c decide_build_input_accumulation.
 */
enum class build_input_decision : std::uint8_t {
  PENDING,       ///< Source is unfinished; caller must neither claim input nor abandon
                 ///< @c build_arrival_ledger
  ACCUMULATING,  ///< Accumulation started on @c dynamic_filter_publication_session against the
                 ///< certified @c complete_build_inventory
  DECLINED,      ///< Input declined or accumulation did not start; caller should abandon
                 ///< @c build_arrival_ledger and continue mandatory join work
};

/**
 * @brief Certifies @p op's build input and either defers, starts accumulation on @p session, or
 *        records and logs the decline reason.
 *
 * Callers (@c hash_join_partition_observer::before_claim and
 * @c sirius_physical_build_filter::decide_accumulation) own eligibility checks, mutex
 * synchronization, and calling @c build_arrival_ledger::abandon when this function returns
 * @c build_input_decision::DECLINED. Decline INFO logging runs under @c sirius::log::log_noexcept
 * so formatting or allocation failures never abort mandatory join work.
 *
 * @pre @p ledger has not already been certified by an earlier call.
 *
 * @param[in]     op            Build-side operator whose input ports are evaluated
 * @param[in,out] ledger        Site's @c build_arrival_ledger
 * @param[in,out] session       Join's @c dynamic_filter_publication_session
 * @param[in]     site_label    Log prefix identifying the operator site
 * @param[in]     decline_label Log phrase identifying the declined accumulation path
 * @return @c build_input_decision::PENDING while the source @c sirius_pipeline is unfinished,
 *         @c build_input_decision::ACCUMULATING if accumulation started, or
 *         @c build_input_decision::DECLINED otherwise
 * @throw std::logic_error if @p ledger was already certified
 */
[[nodiscard]] build_input_decision decide_build_input_accumulation(
  sirius_physical_operator const& op,
  build_arrival_ledger& ledger,
  dynamic_filter_publication_session& session,
  std::string_view site_label,
  std::string_view decline_label);

}  // namespace sirius::op
