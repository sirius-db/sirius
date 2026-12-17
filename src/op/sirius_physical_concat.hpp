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
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_partition_consumer_operator.hpp"
#include "sirius_config.hpp"

#include <cstddef>
#include <functional>
#include <vector>

namespace sirius {
namespace op {

/**
 * @brief Groups batches within an existing input partition layout
 *
 * Traverses batches in repository order for each partition and releases groups based on
 * `_concat_batch_bytes`. `get_next_task_hint` and `get_next_task_input_data` use the same grouping
 * policy so a ready hint always corresponds to data that can be pulled.
 */
class sirius_physical_concat : public sirius_physical_partition_consumer_operator {
 public:
  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }

  static constexpr const SiriusPhysicalOperatorType TYPE = SiriusPhysicalOperatorType::CONCAT;

  explicit sirius_physical_concat(
    duckdb::vector<sirius::logical_type> types,
    std::size_t estimated_cardinality,
    bool concat_all,
    uint64_t concat_batch_bytes = sirius::config::DEFAULT_CONCAT_BATCH_BYTES);

  std::string get_name() const override;

  bool is_source() const override;

  bool is_sink() const override;

  [[nodiscard]] MemoryBarrierType input_barrier_for(
    sirius_physical_operator const& producer) const override;

  std::optional<task_creation_hint> get_next_task_hint() override;

  std::unique_ptr<operator_data> get_next_task_input_data() override;

  std::unique_ptr<operator_data> execute(const operator_data& input_data,
                                         ::cuda::stream_ref stream) override;

  void sink(const operator_data& output_data, ::cuda::stream_ref stream) override;

  //! Configure complete-partition grouping before the first claim. Repeating the current
  //! requirement is safe; changing it after any claim throws std::logic_error.
  void set_concat_all(bool concat_all);

  //! Whether each partition is released as one group once the source pipeline finishes.
  [[nodiscard]] bool concat_all() const { return _concat_all; }

  //! With `concat_all`, lets a partition above `max_chunk_rows` rows leave as several batches of
  //! at most that many rows each (a batch above it alone stays whole) instead of failing at the
  //! cuDF row-count limit. Only for a consumer that takes a partition as several batches.
  //! `before_split` runs before the first batch of a split partition is pushed. Set it before the
  //! first claim; `max_chunk_rows` is below that limit only in tests.
  void allow_build_split(std::function<void()> before_split, std::size_t max_chunk_rows);

  /**
   * @brief Whether this operator will push no further batch for one output partition
   *
   * True once the source pipeline has finished, the partition holds no unclaimed input, and every
   * group claimed from it has been pushed downstream by `sink`. Consumers call this while holding
   * their own operator mutex, and `sink` calls into consumers, so this never waits for the operator
   * lock: it reports false when the lock is busy. The result only moves from false to true.
   *
   * @param[in] partition_idx Output partition, equal to the input partition it is grouped from
   */
  [[nodiscard]] bool partition_output_complete(std::size_t partition_idx);

  [[nodiscard]] std::size_t no_history_peak_memory_estimate(
    const op::input_stats& stats) const override;

 private:
  /**
   * @brief Plans the next batch group for one partition without removing data
   *
   * A group contains the batches before the first batch that would make its cumulative size exceed
   * `_concat_batch_bytes`; the overflowing batch remains for the next group. A batch that exceeds
   * the threshold by itself becomes a single-batch group after another batch arrives or the source
   * pipeline finishes. Finishing the pipeline also releases an under-threshold tail. When
   * `_concat_all` is set, the complete partition becomes one group after the pipeline finishes.
   * Known row counts also bound each group by the cuDF row-count limit; a complete partition
   * above that limit is rejected before any batches are claimed or transferred, unless
   * `allow_build_split` was called: `execute` then packs it into row-bounded batches.
   *
   * The caller must hold the operator mutex `lock`. The plan remains valid while the lock is held
   * because consumers remove batches under the same lock and producers only append batches.
   *
   * @param[in] repo Repository for the operator's input port
   * @param[in] partition_idx Partition to inspect
   * @param[in] pipeline_finished Whether the source pipeline has finished
   * @return Batch identifiers in pull order, or `std::nullopt` when no group is ready
   */
  [[nodiscard]] std::optional<std::vector<uint64_t>> plan_pull_for_partition(
    ::cucascade::shared_data_repository& repo,
    std::size_t partition_idx,
    bool pipeline_finished) const;

  bool _input_claimed = false;
  bool _concat_all;
  uint64_t _concat_batch_bytes;
  //! Set by allow_build_split; empty when a partition must leave as one batch.
  std::function<void()> _before_split;
  std::size_t _max_chunk_rows = 0;
  //! Per partition: groups claimed by get_next_task_input_data whose output sink has not pushed.
  std::vector<std::size_t> _unsunk_groups;
};

/**
 * @brief Whether the CONCAT feeding a consumer port will push no further batch for a partition
 *
 * Returns false unless the port's source pipeline consists of a single CONCAT that is both its
 * source and its sink, so that every batch the port receives comes from that operator's claims.
 * Query this before polling the port's repository: once it returns true, every batch of the
 * partition is already in the repository.
 */
[[nodiscard]] bool concat_partition_output_complete(sirius_physical_operator::port const& port,
                                                    std::size_t partition_idx);

}  // namespace op
}  // namespace sirius
