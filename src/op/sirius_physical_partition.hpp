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

#include "op/aggregate/table_aggregate_pending_state.hpp"
#include "op/partition/partition_exchange.hpp"
#include "op/partition/partition_input_observer.hpp"
#include "pipeline/data_size_estimator.hpp"

#include <atomic>
#include <optional>
#include <utility>

namespace duckdb {
class SiriusContext;
}

namespace sirius::op {

/// Routes rows using explicit keys and a layout resolved before the first input claim.
/// Consumers supply sizing/algorithm policy through a plan-bound partition_exchange.
class sirius_physical_partition : public sirius_physical_operator {
 public:
  /// Size a hash task's input group aims at for each of its output batches. A group hashed
  /// into n partitions leaves n batches of 1/n of it, and a batch below
  /// compression::spill_min_batch_bytes (64 MiB by default) is spilled as it is, one file per
  /// batch. Twice that default, so partitions that come out smaller than the average pass it.
  static constexpr uint64_t kGroupOutputBatchBytes = uint64_t{128} << 20;
  /// The share of its GPU's memory limit a group may be: one eighth. A hash task reserves about
  /// three times its input, so two such tasks run on a GPU at once.
  static constexpr uint64_t kGroupGpuShare = 8;
  /// Decoded bytes of the input batches one hash task takes: @p concat_batch_bytes, or
  /// kGroupOutputBatchBytes for each of @p partitions when that is more, within kGroupGpuShare
  /// of @p gpu_limit_bytes (0: not known, so @p concat_batch_bytes).
  [[nodiscard]] static uint64_t input_group_bytes(uint64_t concat_batch_bytes,
                                                  std::size_t partitions,
                                                  uint64_t gpu_limit_bytes) noexcept;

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
  [[nodiscard]] bool all_ports_empty() override;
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
  /// The GPU memory limit that input groups are sized against. Without it the limit is learned
  /// from the first input that is on a GPU, which an input that arrives in host memory is not.
  void set_gpu_limit(uint64_t bytes) noexcept
  {
    _gpu_limit_bytes.store(bytes, std::memory_order_relaxed);
  }
  /// Makes this partition drain rows that its producer still holds in operator state when the
  /// producer's pipeline ends (see pending_state_source). Once that pipeline has finished, the
  /// partition claims one input-free task per unit of state; the task turns the unit into batches
  /// and publishes them to this partition's own input port, where they are sized, claimed and
  /// routed like every other input batch. Requires a FULL input barrier.
  void set_pending_state_source(std::shared_ptr<pending_state_source> source)
  {
    _pending_state = std::move(source);
  }
  /// Hands the producer state this partition would drain to the operator that now takes the
  /// producer's output (an EXCHANGE_SINK placed between the two); null when it has none.
  [[nodiscard]] std::shared_ptr<pending_state_source> take_pending_state_source()
  {
    return std::exchange(_pending_state, nullptr);
  }
  void set_input_barrier(MemoryBarrierType barrier) { _input_barrier = barrier; }
  [[nodiscard]] MemoryBarrierType input_barrier() const { return _input_barrier; }
  [[nodiscard]] bool is_size_estimation_enabled() const { return _enable_size_estimation; }
  [[nodiscard]] std::vector<int> const& partition_keys() const { return _spec.key_columns; }
  [[nodiscard]] partition_spec const& specification() const { return _spec; }
  /// Whether a task of this partition hashed several input batches into its output batches. Such
  /// an output holds rows of each input: a key that every input batch holds once (the partials of
  /// an aggregate) can repeat in it. Set before the first such output leaves.
  [[nodiscard]] bool groups_input_batches() const noexcept
  {
    return _grouped_input.load(std::memory_order_acquire);
  }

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

  /// Input policy queries; these never claim batches.
  std::optional<task_creation_hint> sizing_hint();
  [[nodiscard]] bool input_complete() const;
  [[nodiscard]] bool input_empty() const;
  partition_input_stats input_statistics(bool use_estimate = false);
  /// The bytes pushed to this input so far, counted only after count_received_bytes().
  [[nodiscard]] uint64_t received_bytes() const noexcept
  {
    return _received_bytes.load(std::memory_order_relaxed);
  }
  void count_received_bytes() noexcept { _count_received = true; }

  /// The input observer certifies a join's build input from the GPU tables pushed to it.
  [[nodiscard]] bool observes_pushed_gpu_batches(std::string_view) const override
  {
    return _input_observer != nullptr;
  }

 protected:
  void on_finalize_operator() override;
  void on_input_batch_pushed(std::string_view, cucascade::data_batch&) override;

 private:
  partition_input_stats compute_input_totals();
  /// The next task's input when it may hold several batches: the waiting batches, in arrival
  /// order, up to operator_params::concat_batch_bytes, or up to kGroupOutputBatchBytes per
  /// partition when that is more and fits kGroupGpuShare of the GPU. nullptr when the port is empty
  /// or this partition takes one batch per task: it does not hash or the input order matters. The
  /// batches of a group are in one memory space; an input observer is told of each of them.
  std::unique_ptr<operator_data> claim_input_group();
  /// Whether hash tasks hold back for now: the input still arrives on a PARTIAL port (or the
  /// partition is sized from an estimate) and fewer bytes than one input group are waiting. A
  /// task started now would leave one small batch per partition for what has arrived, each
  /// spilled as a file of its own.
  /// False once the input is complete, so the last, partial group is taken.
  [[nodiscard]] bool awaits_input_group();
  /// Whether the producer has finished and still holds state no task has claimed.
  [[nodiscard]] bool pending_state_claimable() const;
  uint64_t compute_total_bytes() { return compute_input_totals().bytes; }
  std::optional<uint64_t> estimated_total_input_bytes();

  partition_spec _spec;
  MemoryBarrierType _input_barrier;
  std::atomic<std::shared_ptr<partition_layout const>> _layout;
  std::shared_ptr<partition_exchange> _exchange;
  std::unique_ptr<partition_input_observer> _input_observer;
  std::shared_ptr<pending_state_source> _pending_state;
  duckdb::SiriusContext* _compressed_materialization_observer;
  bool _enable_size_estimation;
  std::optional<pipeline::data_size_estimate> _size_estimate;
  enum class sizing_basis : uint8_t { measured, upstream_complete, projected };
  static char const* sizing_basis_name(sizing_basis);
  sizing_basis _sizing_basis{sizing_basis::measured};
  uint64_t _sizing_bytes{0};
  std::atomic<uint64_t> _actual_bytes{0};
  bool _count_received = false;
  std::atomic<uint64_t> _received_bytes{0};
  /// Hash tasks that succeeded, and the batches they took and left; logged when the operator ends.
  std::atomic<uint64_t> _hash_tasks{0};
  std::atomic<uint64_t> _hash_input_batches{0};
  std::atomic<uint64_t> _hash_output_batches{0};
  std::atomic<bool> _grouped_input{false};
  /// Memory limit of the GPU this partition's batches were last seen on, 0 before one was seen
  /// there. claim_input_group() sizes a group within a share of it.
  std::atomic<uint64_t> _gpu_limit_bytes{0};
};

}  // namespace sirius::op
