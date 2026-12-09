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

#include "op/sirius_physical_operator.hpp"
#include "op/window/cumulative.hpp"
#include "op/window/framed.hpp"
#include "op/window/range_index.hpp"
#include "op/window/ranking.hpp"
#include "op/window/whole_partition.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

namespace sirius::op {

/**
 * @brief Progress state of one primary window cursor across subdivisions and transient retries.
 */
struct window_cursor_progress {
  struct sub_cursor {
    cudf::size_type begin_row = 0;
    cudf::size_type end_row   = 0;
    window_key_tuple first_key;
    window_key_tuple last_key;

    [[nodiscard]] cudf::size_type rows() const noexcept { return end_row - begin_row; }
  };

  bool initialized                   = false;
  std::size_t completed_result_bytes = 0;
  std::vector<sub_cursor> pending_cursors;
  std::vector<std::shared_ptr<cucascade::data_batch>> completed_outputs;
};

/**
 * @brief Task input for one primary cursor of a full-key framed window.
 *
 * `pipelineable_operator_data` holds only `{primary_batch}`, so task locality routes to the
 * primary's home GPU and `prepare_for_processing` only prepares the primary batch. Claimed
 * neighbour batches stay idle until `execute` rehydrates them one at a time.
 */
class window_cursor_task_data final : public pipelineable_operator_data {
 public:
  window_cursor_task_data(
    std::size_t primary_index,
    std::shared_ptr<cucascade::data_batch> primary_batch,
    std::vector<std::pair<std::size_t, std::shared_ptr<cucascade::data_batch>>> neighbours,
    std::size_t admission_bytes = 0,
    std::shared_ptr<window_cursor_progress> progress_ptr =
      std::make_shared<window_cursor_progress>())
    : pipelineable_operator_data(
        std::vector<std::shared_ptr<cucascade::data_batch>>{std::move(primary_batch)}),
      _primary_index(primary_index),
      _neighbours(std::move(neighbours)),
      _admission_bytes(admission_bytes),
      _progress(std::move(progress_ptr))
  {
  }

  [[nodiscard]] bool exclude_from_memory_history() const noexcept override { return true; }

  [[nodiscard]] std::size_t get_estimated_size_in_bytes() const override
  {
    return std::max(pipelineable_operator_data::get_estimated_size_in_bytes(), _admission_bytes);
  }

  [[nodiscard]] std::unique_ptr<pipelineable_operator_data> with_batches_preserving_rows(
    std::vector<std::shared_ptr<cucascade::data_batch>> batches) const override
  {
    if (batches.size() != 1) {
      throw std::invalid_argument("window_cursor_task_data expects one primary batch");
    }
    auto replacement = std::make_unique<window_cursor_task_data>(
      _primary_index, std::move(batches.front()), _neighbours, _admission_bytes, _progress);
    replacement->adopt_row_identity(*this);
    return replacement;
  }

  [[nodiscard]] std::size_t primary_index() const noexcept { return _primary_index; }
  [[nodiscard]] std::vector<std::pair<std::size_t, std::shared_ptr<cucascade::data_batch>>> const&
  neighbours() const noexcept
  {
    return _neighbours;
  }
  [[nodiscard]] window_cursor_progress& progress() const noexcept { return *_progress; }

 private:
  std::size_t _primary_index;
  std::vector<std::pair<std::size_t, std::shared_ptr<cucascade::data_batch>>> _neighbours;
  std::size_t _admission_bytes;
  std::shared_ptr<window_cursor_progress> _progress;
};

/// The input a window needs, and so the exchange the planner puts under it.
enum class window_exchange : std::uint8_t {
  /// Complete hash buckets from PARTITION → CONCAT, unsorted.
  hash,
  /// Complete groups from MERGE_SORT, cut on the partition keys only.
  sorted,
  /// Sorted ranges cut on the full window key, across a FULL barrier.
  sorted_full_key,
};

/// How the sorted exchange under a framed window cuts its ranges.
enum class framed_cut_mode : std::uint8_t {
  /// Cut on the partition keys only (split_equal_keys::no); each range holds complete partitions.
  partition_keys,
  /// Cut on the full window key (split_equal_keys::yes); partitions and peer runs may span ranges.
  full_key,
};

/**
 * @brief Pipelineable adapter that evaluates window functions over complete groups of partitions.
 *
 * A window evaluates one of: aggregates over the whole partition, ranking functions over the
 * window ORDER BY, running aggregates over the window ORDER BY (the frame `ROWS BETWEEN UNBOUNDED
 * PRECEDING AND CURRENT ROW`), or aggregates over other frames of the window ORDER BY (framed
 * mode). The child must publish batches that each hold every row of the partitions they contain.
 *
 * Whole-partition, ranking and running windows read hash buckets: PARTITION and CONCAT do the
 * routing and apply the FULL barrier, and each batch is one bucket.
 *
 * A framed window reads the ranges of a distributed sort on the partition keys followed by the
 * order keys. Range boundaries are cut on the partition keys only, so a partition is never split
 * between ranges, and each batch is one merged range, already sorted. MERGE_SORT must publish a
 * range as a single batch: a range divided between batches would split a partition. A range can
 * be windowed as soon as MERGE_SORT publishes it, so the input port is a PIPELINE barrier. Range
 * sizing is only as good as the sort's sample and the estimated cardinality, and a range that
 * does not fit fails in MERGE_SORT before the window runs.
 *
 * A task evaluates one batch, a bucket or a merged range, as one cuDF table on one GPU. A batch
 * holds every row of each partition it contains, so a single partition is never split. Limits on
 * a batch:
 * - Its row count must stay below the `cudf::size_type` limit (2^31 - 1). CONCAT rejects a bucket
 *   above it. A merged range is one cuDF table, so it is under the limit when it arrives.
 * - Its input and results must fit in the GPU's memory. `execute` rejects a batch whose known
 *   lower bound exceeds the memory space's maximum.
 *
 * A partition larger than either limit is not handled by this operator.
 */
class sirius_physical_window : public sirius_physical_operator {
 public:
  static constexpr auto TYPE = SiriusPhysicalOperatorType::WINDOW;

  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    // Neither hash buckets nor merged ranges, which are windowed as they arrive, preserve the
    // input's global sequence.
    return sirius::OrderPreservationType::NO_ORDER;
  }

  /// A window of aggregates over the whole partition, evaluated by @p plan. The plan's group
  /// columns are the partition columns.
  sirius_physical_window(duckdb::vector<logical_type> output_types,
                         duckdb::vector<logical_type> prepared_types,
                         std::size_t input_width,
                         whole_partition_plan plan,
                         std::size_t estimated_cardinality);

  /// A window of ranking functions over the window ORDER BY.
  sirius_physical_window(duckdb::vector<logical_type> output_types,
                         duckdb::vector<logical_type> prepared_types,
                         std::size_t input_width,
                         std::vector<cudf::size_type> partition_columns,
                         window_order order,
                         std::vector<ranking_function> ranking_functions,
                         std::size_t estimated_cardinality);

  /// A window of running aggregates over the window ORDER BY.
  sirius_physical_window(duckdb::vector<logical_type> output_types,
                         duckdb::vector<logical_type> prepared_types,
                         std::size_t input_width,
                         std::vector<cudf::size_type> partition_columns,
                         window_order order,
                         std::vector<window_aggregate> cumulative_aggregates,
                         std::size_t estimated_cardinality);

  /// A window of framed aggregates over input sorted on the partition and order keys, evaluated by
  /// @p plan. Partition-cut mode requires at least one partition column; full-key mode requires at
  /// least one partition or order column.
  sirius_physical_window(duckdb::vector<logical_type> output_types,
                         duckdb::vector<logical_type> prepared_types,
                         std::size_t input_width,
                         framed_window_plan plan,
                         std::size_t estimated_cardinality,
                         framed_cut_mode cut_mode = framed_cut_mode::partition_keys);

  bool is_source() const override { return true; }

  std::unique_ptr<operator_data> get_next_task_input_data() override;

  std::unique_ptr<operator_data> execute(operator_data const& input,
                                         ::cuda::stream_ref stream) override;
  std::size_t no_history_peak_memory_estimate(input_stats const& stats) const override;

  /// The indices of the partition key columns in the prepared input.
  std::vector<cudf::size_type> const& partition_columns() const { return _partition_columns; }

  /// The exchange this window's input must come from.
  [[nodiscard]] window_exchange input_exchange() const;

  /// The window ORDER BY. Empty for a window of aggregates over the whole partition.
  [[nodiscard]] window_order const& order() const;

  /// The host range index populated by `WINDOW_INDEX` for a full-key sorted window, or nullptr.
  [[nodiscard]] std::shared_ptr<window_range_index> range_index() const;

  /// Logical target types for full-key columns that must be widened when indexed (e.g. a RANGE
  /// offset's order key), aligned with `(partition_columns ++ order.columns)`.
  [[nodiscard]] std::vector<std::optional<cudf::data_type>> restore_key_types() const;

  /// A partition-cut sorted window takes merged ranges as soon as they are published; a full-key
  /// sorted window waits for the complete range index across a FULL barrier.
  [[nodiscard]] MemoryBarrierType input_barrier_for(
    sirius_physical_operator const& producer) const override;

  /// Number of cursor subdivisions performed across tasks of this operator.
  [[nodiscard]] std::size_t subdivision_count() const noexcept
  {
    return _subdivision_count.load(std::memory_order_relaxed);
  }

  /// Test hooks for bounding per-cursor memory or concatenated row capacity.
  void set_max_cursor_bytes_for_testing(std::optional<std::size_t> bytes) noexcept
  {
    _max_cursor_bytes_override = bytes;
  }
  void set_max_concatenated_rows_for_testing(std::optional<std::size_t> rows) noexcept
  {
    _max_cursor_rows_override = rows;
  }

 private:
  std::unique_ptr<operator_data> execute_framed_cursor(window_cursor_task_data const& task_data,
                                                       ::cuda::stream_ref stream);
  struct ranking_mode {
    window_order order;
    std::vector<ranking_function> functions;
  };

  struct cumulative_mode {
    window_order order;
    std::vector<window_aggregate> aggregates;
  };

  struct framed_mode {
    framed_window_plan plan;
    framed_cut_mode cut_mode;
    std::shared_ptr<window_range_index> range_index;
    std::optional<window_repository_claims> claims;
    bool allow_detached_rows = false;
  };

  /// Cold-start estimate of the memory a task needs for a bucket.
  std::size_t workspace_bytes(std::size_t rows, std::size_t input_bytes) const;
  duckdb::vector<logical_type> _prepared_types;
  std::size_t _input_width;
  std::vector<cudf::size_type> _partition_columns;
  std::variant<whole_partition_plan, ranking_mode, cumulative_mode, framed_mode> _mode;
  std::atomic<std::size_t> _subdivision_count{0};
  std::optional<std::size_t> _max_cursor_bytes_override;
  std::optional<std::size_t> _max_cursor_rows_override;
};

}  // namespace sirius::op
