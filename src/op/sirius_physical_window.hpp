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
#include "pipeline/gpu_task_workspace.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

namespace sirius::op {

/**
 * @brief Task input for one primary partition of a full-key framed window: its pre-sliced
 * active-column ghost batches and its full-width primary batch at `primary_slot()`.
 */
class window_framed_task_data final : public pipelineable_operator_data,
                                      public pipeline::gpu_task_workspace {
 public:
  window_framed_task_data(std::vector<std::shared_ptr<cucascade::data_batch>> batches,
                          std::size_t primary_slot,
                          window_range_descriptor const* range       = nullptr,
                          window_group_carries const* carries        = nullptr,
                          std::optional<std::size_t> first_reply     = std::nullopt,
                          std::optional<std::size_t> workspace       = std::nullopt,
                          std::vector<cudf::size_type> reply_offsets = {})
    : pipelineable_operator_data(std::move(batches)),
      gpu_task_workspace(workspace),
      _primary_slot(primary_slot),
      _range(range),
      _carries(carries),
      _first_reply(first_reply),
      _reply_offsets(std::move(reply_offsets))
  {
  }

  [[nodiscard]] std::unique_ptr<pipelineable_operator_data> with_batches_preserving_rows(
    std::vector<std::shared_ptr<cucascade::data_batch>> batches) const override
  {
    auto replacement = std::make_unique<window_framed_task_data>(std::move(batches),
                                                                 _primary_slot,
                                                                 _range,
                                                                 _carries,
                                                                 _first_reply,
                                                                 estimated_workspace_bytes(),
                                                                 _reply_offsets);
    replacement->adopt_row_identity(*this);
    return replacement;
  }

  [[nodiscard]] std::size_t primary_slot() const noexcept { return _primary_slot; }

  [[nodiscard]] window_range_descriptor const* range() const noexcept { return _range; }
  [[nodiscard]] window_group_carries const* carries() const noexcept { return _carries; }
  [[nodiscard]] std::optional<std::size_t> first_reply() const noexcept { return _first_reply; }

  [[nodiscard]] auto const& reply_offsets() const noexcept { return _reply_offsets; }

 private:
  std::size_t _primary_slot;
  window_range_descriptor const* _range;
  window_group_carries const* _carries;
  std::optional<std::size_t> _first_reply;
  std::vector<cudf::size_type> _reply_offsets;
};

/// The input a window needs, and so the exchange the planner puts under it.
enum class window_exchange : std::uint8_t {
  /// Complete hash buckets from PARTITION → CONCAT, unsorted.
  hash,
  /// Complete groups from MERGE_SORT, cut on the partition keys only.
  sorted,
  /// Sorted ranges cut on the full window key, pre-sliced by WINDOW_GHOST_SLICE across a FULL
  /// barrier.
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
 * @brief Pipelineable adapter that evaluates window functions over complete buckets or pre-sliced
 * sorted ranges.
 *
 * A window evaluates one of: aggregates over the whole partition, ranking functions over the
 * window ORDER BY, running aggregates over the window ORDER BY (the frame `ROWS BETWEEN UNBOUNDED
 * PRECEDING AND CURRENT ROW`), or aggregates over other frames of the window ORDER BY (framed
 * mode).
 *
 * Whole-partition, ranking and running windows read hash buckets: PARTITION and CONCAT do the
 * routing and apply the FULL barrier, and each batch is one bucket.
 *
 * A framed window reads sorted ranges on `(partition_keys, order_keys)`:
 * - In `partition_keys` mode, boundaries cut on partition keys only so each merged range is
 *   evaluated independently across a `PIPELINE` barrier.
 * - In `full_key` mode, `MERGE_SORT → WINDOW_INDEX` records range bounding boxes and
 *   `WINDOW_GHOST_SLICE` delivers each primary range alongside its pre-sliced active-column ghost
 *   intervals into partition `p` across a `FULL` barrier. Each `WINDOW` task concatenates the
 *   active columns in source order, evaluates `evaluate_framed_window` on the primary cursor slice,
 *   and pairs the results with the primary's payload columns.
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

  /// Prepared input schema expected by this window.
  [[nodiscard]] duckdb::vector<logical_type> const& prepared_types() const noexcept
  {
    return _prepared_types;
  }

  /// The exchange this window's input must come from.
  [[nodiscard]] window_exchange input_exchange() const;

  /// The window ORDER BY. Empty for a window of aggregates over the whole partition.
  [[nodiscard]] window_order const& order() const;

  /// Framed evaluation plan when in framed mode, or nullptr otherwise.
  [[nodiscard]] framed_window_plan const* framed_plan() const noexcept;

  void set_carry_index(std::shared_ptr<window_range_index> index, bool carry_only);
  void use_endpoint_replies(std::shared_ptr<window_range_index> index);

  /// Logical target types for full-key columns that must be widened when indexed (e.g. a RANGE
  /// offset's order key), aligned with `(partition_columns ++ order.columns)`.
  [[nodiscard]] std::vector<std::optional<cudf::data_type>> restore_key_types() const;

  /// A partition-cut sorted window takes merged ranges as soon as they are published; a full-key
  /// sorted window waits for pre-sliced partition inputs across a FULL barrier.
  [[nodiscard]] MemoryBarrierType input_barrier_for(
    sirius_physical_operator const& producer) const override;

 private:
  std::unique_ptr<operator_data> execute_framed_partition(window_framed_task_data const& task_data,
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
    window_order input_order;
    framed_window_plan plan;
    framed_cut_mode cut_mode;
    std::size_t next_partition = 0;
    std::shared_ptr<window_range_index> carry_index{};
    std::optional<std::vector<window_group_carries>> carries{};
    bool carry_only       = false;
    bool endpoint_replies = false;
  };

  /// Cold-start estimate of the memory a task needs for a bucket.
  std::size_t workspace_bytes(std::size_t rows, std::size_t input_bytes) const;
  duckdb::vector<logical_type> _prepared_types;
  std::size_t _input_width;
  std::vector<cudf::size_type> _partition_columns;
  std::variant<whole_partition_plan, ranking_mode, cumulative_mode, framed_mode> _mode;
};

}  // namespace sirius::op
