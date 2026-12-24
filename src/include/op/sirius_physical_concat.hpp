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

#include "duckdb/execution/physical_operator.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_order.hpp"
#include "op/sirius_physical_partition_consumer_operator.hpp"
#include "op/sirius_physical_top_n.hpp"
#include "sirius_config.hpp"

#include <array>
#include <atomic>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

namespace sirius {
namespace op {

class sirius_physical_concat : public sirius_physical_partition_consumer_operator {
 public:
  static constexpr const SiriusPhysicalOperatorType TYPE = SiriusPhysicalOperatorType::CONCAT;

  //! `downstream_join` is the HJ/NLJ this CONCAT feeds — not the tree parent (that is
  //! `_parent_op`, stamped by `set_parent_ops`). Its join type picks `_concat_all`; the
  //! pointer is retained for the legacy converter's destination lookup.
  explicit sirius_physical_concat(
    duckdb::vector<sirius::logical_type> types,
    std::size_t estimated_cardinality,
    sirius_physical_operator* downstream_join,
    bool is_build,
    uint64_t concat_batch_bytes = sirius::config::DEFAULT_CONCAT_BATCH_BYTES);

  std::string get_name() const override;

  bool is_source() const override;

  bool is_sink() const override;

  bool is_build_concat() const;

  //! The downstream HJ/NLJ this CONCAT feeds; distinct from `get_parent_op()` (tree parent).
  [[nodiscard]] sirius_physical_operator* get_downstream_join() const noexcept
  {
    return _downstream_join;
  }

  std::optional<task_creation_hint> get_next_task_hint() override;

  std::unique_ptr<operator_data> get_next_task_input_data() override;

  std::unique_ptr<operator_data> execute(const operator_data& input_data,
                                         rmm::cuda_stream_view stream) override;

  void sink(const operator_data& output_data, rmm::cuda_stream_view stream) override;

  //! Used when PARTITION + `get_partition_strategy` selects BUILD_PROBE: merge all build batches
  //! before the join so the hash join sees a single build batch.
  void set_concat_all(bool concat_all);

  /// Final concat_all (ctor baseline + any set_concat_all override).
  [[nodiscard]] bool is_concat_all() const;

  /// Target output size (the ctor's concat_batch_bytes).
  [[nodiscard]] uint64_t get_concat_batch_bytes() const noexcept;

  /// Pop batches of at least the target size alone and report READY for them while upstream runs.
  /// Call before any task is claimed. Idempotent. No effect while concat_all is true.
  void enable_sized_batch_forwarding();

  [[nodiscard]] bool is_sized_batch_forwarding_enabled() const;

  /// Monotonic counters, maintained whether or not forwarding is enabled.
  struct forwarding_stats {
    uint64_t forwarded_tasks;       ///< 1-batch tasks → data_batch::to_idle (no payload copy)
    uint64_t concat_tasks;          ///< tasks that ran gpu_merge_impl::concat
    uint64_t concat_input_batches;  ///< inputs consumed by concat_tasks
    uint64_t bytes_copied;          ///< sum of input bytes of concat_tasks
    /// One bucket per possible floor(log2) of a uint64_t byte count.
    static constexpr std::size_t output_size_histogram_buckets =
      std::numeric_limits<uint64_t>::digits;
    std::array<uint64_t, output_size_histogram_buckets>
      output_size_log2_histogram;  ///< bucket = floor(log2(max(bytes,1)))
  };

  [[nodiscard]] forwarding_stats get_forwarding_stats() const noexcept;

  [[nodiscard]] std::size_t no_history_peak_memory_estimate(
    const op::input_stats& stats) const override;

 protected:
  void on_finalize_operator() override;

 private:
  [[nodiscard]] bool sized_forwarding_active_locked() const noexcept
  {
    return _forward_sized_batches && !_concat_all;
  }

  //! First batch of at least `_concat_batch_bytes`, scanning partitions in order, as
  //! {partition, batch_id}. Uses non-blocking reads: a batch another reader holds is skipped.
  //! Caller holds `lock`; meaningful only when `sized_forwarding_active_locked()`.
  [[nodiscard]] std::optional<std::pair<size_t, uint64_t>> find_sized_batch_locked() const;

  //! First batch of at least `_concat_batch_bytes` in partition `partition_idx`, in repo order.
  //! The per-partition rule behind find_sized_batch_locked (same non-blocking reads). Caller holds
  //! `lock`.
  [[nodiscard]] std::optional<uint64_t> find_sized_batch_in_partition_locked(
    size_t partition_idx) const;

  //! The group the cumulative grouping would pull from `partition_idx` (in repo order, stopping
  //! before the batch that overflows the target; an oversized first batch is pulled alone).
  //! `complete` is true when at least one batch stays queued after the pull. Caller holds `lock`.
  struct small_group {
    std::vector<uint64_t> batch_ids;
    bool complete = false;
  };
  [[nodiscard]] small_group plan_small_group_locked(size_t partition_idx) const;

  [[nodiscard]] port* single_port_locked() const;

  void record_output_size(uint64_t bytes) noexcept;

  bool _is_build;
  bool _concat_all;
  uint64_t _concat_batch_bytes;
  bool _forward_sized_batches = false;  ///< guarded by `lock`
  //! Non-owning. Captured at construction from the `downstream_join` ctor argument.
  sirius_physical_operator* _downstream_join = nullptr;

  //! Lock-free: execute() runs concurrently and must not take `lock`.
  std::atomic<uint64_t> _forwarded_tasks{0};
  std::atomic<uint64_t> _concat_tasks{0};
  std::atomic<uint64_t> _concat_input_batches{0};
  std::atomic<uint64_t> _bytes_copied{0};
  std::array<std::atomic<uint64_t>, forwarding_stats::output_size_histogram_buckets>
    _output_size_log2_histogram{};
};

}  // namespace op
}  // namespace sirius
