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

#pragma once

#include "op/partition/partition_exchange.hpp"
#include "op/partition/partition_input_observer.hpp"
#include "pipeline/data_size_estimator.hpp"

#include <atomic>
#include <cstddef>
#include <mutex>
#include <optional>
#include <vector>

namespace duckdb {
class SiriusContext;
}

namespace sirius::op {

/// Routes rows using explicit keys and a layout resolved before the first input claim.
/// Consumers supply sizing/algorithm policy through a plan-bound partition_exchange.
class sirius_physical_partition : public sirius_physical_operator {
 public:
  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }

  static constexpr auto TYPE = SiriusPhysicalOperatorType::PARTITION;
  sirius_physical_partition(duckdb::vector<sirius::logical_type> types,
                            std::size_t estimated_cardinality,
                            partition_spec spec,
                            MemoryBarrierType input_barrier = MemoryBarrierType::FULL,
                            duckdb::SiriusContext* observer = nullptr,
                            bool enable_size_estimation     = false);

  std::string get_name() const override;
  bool is_source() const override;
  bool is_sink() const override;
  MemoryBarrierType input_barrier_for(sirius_physical_operator const& producer) const override;
  void build_pipelines(pipeline::sirius_pipeline& current,
                       pipeline::sirius_meta_pipeline& meta_pipeline) override;
  std::unique_ptr<operator_data> execute(operator_data const&, ::cuda::stream_ref) override;
  void sink(operator_data const&, ::cuda::stream_ref) override;
  std::optional<task_creation_hint> get_next_task_hint() override;
  std::unique_ptr<operator_data> get_next_task_input_data() override;
  std::size_t no_history_peak_memory_estimate(input_stats const&) const override;

  /// Plan-time bindings. No tasks or arrivals may precede these calls.
  void set_exchange(std::shared_ptr<partition_exchange> exchange)
  {
    _exchange = std::move(exchange);
  }
  void set_input_observer(std::unique_ptr<partition_input_observer> observer)
  {
    _input_observer = std::move(observer);
  }
  void set_input_barrier(MemoryBarrierType barrier) { _input_barrier = barrier; }
  [[nodiscard]] MemoryBarrierType input_barrier() const { return _input_barrier; }
  [[nodiscard]] bool is_size_estimation_enabled() const { return _enable_size_estimation; }
  [[nodiscard]] std::vector<int> const& partition_keys() const { return _spec.key_columns; }
  [[nodiscard]] partition_spec const& specification() const { return _spec; }

  /// Fixed layouts need no consumer or negotiation. Also used by a bound exchange's transaction.
  void set_layout(partition_layout layout);
  void set_fixed_layout(partition_layout layout)
  {
    _exchange.reset();
    set_layout(std::move(layout));
  }
  [[nodiscard]] std::shared_ptr<partition_exchange> exchange() const { return _exchange; }
  [[nodiscard]] std::shared_ptr<partition_layout const> layout() const
  {
    return _layout.load(std::memory_order_acquire);
  }

  /**
   * @brief What this operator's tasks have claimed and routed so far
   *
   * A claim is recorded when a task is given its input, an output batch's size before the batch is
   * deposited downstream, and the input as routed after its whole output is deposited. The record
   * is therefore never behind what a downstream repository shows, and it does not change with what
   * later happens to a routed batch: a consumer claiming it, a move to another memory tier, or a
   * lock held on it.
   */
  struct routing_record {
    /**
     * @brief The batches routed to one destination, added up
     *
     * Sums saturate, and a size that cannot be read counts as the largest value.
     */
    struct routed_total {
      /**
       * @brief The `landed_size_in_bytes` of the batches: their decoded bytes as they are in GPU
       * memory after a move to host memory and back, which is at least their decoded bytes now
       */
      std::size_t bytes = 0;
      /**
       * @brief Rows
       */
      std::size_t rows = 0;

      [[nodiscard]] bool operator==(routed_total const&) const = default;
    };

    /**
     * @brief What each destination received; a destination past the end received nothing
     */
    std::vector<routed_total> destinations;
    /**
     * @brief Inputs that tasks have claimed
     */
    std::size_t claimed_inputs = 0;
    /**
     * @brief Claimed inputs whose whole output has been deposited downstream
     */
    std::size_t routed_inputs = 0;

    /**
     * @brief Whether every claimed input has been routed
     *
     * Once the operator's pipeline has finished this no longer changes, and it stays false if a
     * task failed or was abandoned before its deposit.
     */
    [[nodiscard]] bool input_routed() const noexcept { return claimed_inputs == routed_inputs; }
  };

  /**
   * @brief A copy of the current `routing_record`
   *
   * Takes this operator's routing mutex, which `sink` and `get_next_task_input_data` hold only to
   * update the record.
   */
  [[nodiscard]] routing_record routing() const;

  /// Input policy queries; these never claim batches.
  std::optional<task_creation_hint> sizing_hint();
  [[nodiscard]] bool input_complete() const;
  [[nodiscard]] bool input_empty() const;
  partition_input_stats input_statistics(bool use_estimate = false);

 protected:
  void on_finalize_operator() override;
  void on_input_batch_pushed(std::string_view, cucascade::data_batch&) override;

 private:
  partition_input_stats compute_input_totals();
  uint64_t compute_total_bytes() { return compute_input_totals().bytes; }
  std::optional<uint64_t> estimated_total_input_bytes();

  partition_spec _spec;
  MemoryBarrierType _input_barrier;
  std::atomic<std::shared_ptr<partition_layout const>> _layout;
  std::shared_ptr<partition_exchange> _exchange;
  std::unique_ptr<partition_input_observer> _input_observer;
  duckdb::SiriusContext* _compressed_materialization_observer;
  bool _enable_size_estimation;
  std::optional<pipeline::data_size_estimate> _size_estimate;
  enum class sizing_basis : uint8_t { measured, upstream_complete, projected };
  static char const* sizing_basis_name(sizing_basis);
  sizing_basis _sizing_basis{sizing_basis::measured};
  uint64_t _sizing_bytes{0};
  std::atomic<uint64_t> _actual_bytes{0};
  mutable std::mutex _routing_mutex;
  routing_record _routing;  ///< Guarded by `_routing_mutex`
};

}  // namespace sirius::op
