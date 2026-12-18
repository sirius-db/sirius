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

#include "op/cross_worker_sort_boundaries.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_order.hpp"
#include "op/sort_key_sample.hpp"
#include "op/sort_range_count.hpp"
#include "op/sort_range_layout.hpp"
#include "pipeline/data_size_estimator.hpp"
#include "sirius_config.hpp"

#include <cudf/column/column.hpp>
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <cuda/memory_resource>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace sirius {
namespace exec {
class query_lifecycle_registry;
}  // namespace exec

namespace op {

//! Whether SORT_PARTITION may split rows that equal a range boundary across ranges.
//!
//! A plain ORDER BY passes `yes`: a run of equal keys larger than a range is then spread over
//! several ranges, and any split of rows equal on the full sort key is still sorted. A sort that
//! assembles window partitions passes `no`: every row of a partition must reach one range.
enum class split_equal_keys : uint8_t { no, yes };

class sirius_physical_sort_sample : public sirius_physical_operator {
 public:
  using range_sample_stats = sort_range_layout::stats;

  /**
   * @brief Where the boundary task puts the partitions it chooses.
   *
   * The planner hands it to the operators that cut rows by it: SORT_PARTITION and, in a
   * distributed sort, the range EXCHANGE_SINK. They read the layout, not this operator.
   *
   * Only tests use the forwarding accessors. get_input_batch_count() reads an atomic counter
   * and get_num_partitions() returns 1 until the layout is ready. Both are safe at any time.
   *
   * Wait for ready() before reading get_range_sample_stats() or get_equal_key_fractions().
   * Tests that keep the boundary task from running can also inspect the defaults (initial
   * statistics and empty fractions), including between the two tasks of a cross-worker sort.
   * Call get_partition_boundaries() only after ready(), with more than one partition and
   * before SORT_PARTITION releases the boundary rows.
   */
  [[nodiscard]] std::shared_ptr<sort_range_layout> const& range_layout() const noexcept
  {
    return _layout;
  }

  [[nodiscard]] range_sample_stats const& get_range_sample_stats() const noexcept
  {
    return _layout->sample_stats();
  }
  [[nodiscard]] std::uint64_t get_input_batch_count() const noexcept
  {
    return _layout->input_batches();
  }
  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }

  //! Where the boundary work stands. With a cross-worker hook it takes two tasks, SHARING then
  //! SCHEDULED, with no task while the other processes' samples are awaited (SHARED). Without
  //! one it takes one task: NOT_DONE, SCHEDULED, DONE.
  enum class BoundaryState : uint8_t {
    NOT_DONE,
    SHARING,    //!< The task that gives this process's sample is claimed.
    SHARED,     //!< This process's sample is given.
    SCHEDULED,  //!< The task that makes the boundaries is claimed.
    DONE
  };

  static constexpr const SiriusPhysicalOperatorType TYPE = SiriusPhysicalOperatorType::SORT_SAMPLE;

  //! @p split has no default: every caller chooses whether equal keys may be split.
  sirius_physical_sort_sample(
    sirius_physical_order* order_by,
    op::split_equal_keys split,
    uint64_t sort_sample_bytes           = config::DEFAULT_SORT_SAMPLE_BYTES,
    uint64_t max_partition_bytes         = 0,
    double max_partition_memory_fraction = config::DEFAULT_MAX_SORT_PARTITION_MEMORY_FRACTION);

  sirius_physical_sort_sample(
    duckdb::vector<sirius::logical_type> types,
    duckdb::vector<duckdb::BoundOrderByNode> orders,
    std::size_t estimated_cardinality,
    op::split_equal_keys split,
    uint64_t sort_sample_bytes           = config::DEFAULT_SORT_SAMPLE_BYTES,
    uint64_t max_partition_bytes         = 0,
    double max_partition_memory_fraction = config::DEFAULT_MAX_SORT_PARTITION_MEMORY_FRACTION);

  //! Order specification (copied from ORDER_BY) — determines which columns to sample
  duckdb::vector<duckdb::BoundOrderByNode> orders;

  //! Input bytes to see before the boundaries are chosen; 0 waits for all the input. Input that
  //! ends first is used whole.
  [[nodiscard]] uint64_t sort_sample_bytes() const noexcept { return _sort_sample_bytes; }
  //! Set while planning: a distributed plan's description gives every worker's sample one size.
  void set_sort_sample_bytes(uint64_t bytes) noexcept { _sort_sample_bytes = bytes; }
  //! Max partition bytes, or 0 to size partitions from the GPU memory fraction.
  [[nodiscard]] size_t max_partition_bytes_override() const noexcept
  {
    return _max_partition_bytes_override;
  }
  //! Fraction of available GPU memory per partition.
  [[nodiscard]] double max_partition_memory_fraction() const noexcept
  {
    return _max_partition_memory_fraction;
  }

  /// Set the number of leading sort keys that range boundaries are sampled and compared on.
  ///
  /// By default all keys are used. A boundary row holds only these keys, and SORT_PARTITION
  /// compares only these keys when it cuts a batch. The count does not change how ties are
  /// treated: see get_partition_boundaries().
  ///
  /// Splitting equal keys needs boundaries on every sort key, so a shorter prefix is only valid
  /// with split_equal_keys::no.
  ///
  /// @throws std::invalid_argument if @p count is zero or larger than the number of sort keys, or
  /// smaller than it while equal keys are split.
  void set_boundary_key_count(std::size_t count);

  /// Number of leading sort keys the range boundaries are computed and compared on.
  [[nodiscard]] std::size_t boundary_key_count() const
  {
    return _boundary_key_count.value_or(orders.size());
  }

 public:
  bool is_source() const override { return true; }
  // SORT_SAMPLE is not a pipeline sink — it runs as an intermediate operator in the
  // SORT_PARTITION pipeline, so the tree-based build matches the legacy 3-pipeline shape.
  bool is_sink() const override { return false; }

  std::unique_ptr<operator_data> execute(const operator_data& input_data,
                                         ::cuda::stream_ref stream) override;

  /**
   * @brief The key rows the boundaries are picked from.
   *
   * The SORT_KEY_SAMPLE that ends the producing pipeline adds the key rows of every sorted batch
   * before the batch reaches this operator's input port. Nothing is kept once the boundaries are
   * chosen.
   */
  [[nodiscard]] std::shared_ptr<sort_key_sample> const& key_sample() const noexcept
  {
    return _key_sample;
  }

  //! The input whose key rows have been added so far.
  [[nodiscard]] sort_key_sample::totals sampled_input() const { return _key_sample->seen(); }

  //! Cap on the key rows kept for the boundaries. Set while planning, before key_sample() is
  //! given to the SORT_KEY_SAMPLE.
  //! @throws std::logic_error once key_sample() is shared, a batch was added or the boundary task
  //! was claimed.
  void set_max_sample_key_rows(std::size_t rows)
  {
    if (boundary_state() != BoundaryState::NOT_DONE || _key_sample.use_count() != 1 ||
        _key_sample->seen().batches != 0) {
      throw std::logic_error(
        "[sirius_physical_sort_sample::set_max_sample_key_rows] the plan cannot change during "
        "execution");
    }
    _key_sample = std::make_shared<sort_key_sample>(rows);
  }

  //! READY for the boundary task once the input has ended, or once key rows of sort_sample_bytes()
  //! of it were added when that is not 0; afterwards as the base class. With a cross-worker hook,
  //! READY again for the task that makes the boundaries once every process has shared its sample.
  std::optional<task_creation_hint> get_next_task_hint() override;

  //! One batch for the boundary task, which reads its sample from key_sample(), then one batch at
  //! a time. With a cross-worker hook the two boundary tasks take no batch
  //! (input_free_operator_data), so the batches stay in the port until the boundaries are made.
  //! A boundary task stays out of the pipeline's memory history: see
  //! no_history_peak_memory_estimate().
  //! @throws what made the hook's sharing fail, in place of the task that makes the boundaries.
  std::unique_ptr<operator_data> get_next_task_input_data() override;

  //! Get the computed partition boundaries: P-1 rows, each holding the first
  //! boundary_key_count() sort key columns.
  //!
  //! Without equal-key splitting, SORT_PARTITION cuts a batch before the first row not less than
  //! each boundary, so rows that are equal on the boundary keys always land in the same range. A
  //! repeated boundary could then only yield an empty range, so repeats are removed and P counts
  //! distinct boundaries (unless removing them hits an error the task would retry on: then the
  //! repeats stay). The first range can still be empty, when the first boundary is the smallest
  //! key in the input.
  //!
  //! When splitting equal keys, get_equal_key_fractions() gives the fraction of matching rows
  //! preceding each boundary. Repeated boundaries are then different cuts and all of them stay.
  //! Boundaries that share one sampled key can share its row: see get_boundary_rows().
  const cudf::table& get_partition_boundaries() const { return *_layout->partition_boundaries(); }
  [[nodiscard]] std::vector<double> const& get_equal_key_fractions() const noexcept
  {
    return _layout->equal_key_fractions();
  }
  //! For each of the P-1 boundaries, the row of get_partition_boundaries() that is its key. Empty
  //! when that table holds one row for each boundary in order.
  [[nodiscard]] std::vector<cudf::size_type> const& get_boundary_rows() const noexcept
  {
    return _layout->boundary_rows();
  }

  //! Get the computed number of partitions
  size_t get_num_partitions() const { return _layout->num_partitions(); }

  //! Whether the boundary work is done (BoundaryState::DONE). The layout is ready by then. What
  //! waits for the boundaries reads the layout's ready(), not this: only tests call it.
  bool boundaries_computed() const
  {
    return _boundary_state.load(std::memory_order_acquire) == BoundaryState::DONE;
  }

  //! Boundaries come from @p hook instead of this operator's sample alone. Set while planning.
  //! The processes weight their samples by sort_sample_bytes(), so a sort left at 0 takes
  //! @p sample_bytes of input instead, unless that is 0 too.
  //! @throws std::logic_error once the boundary task has been claimed.
  void set_cross_worker_boundaries(std::shared_ptr<cross_worker_sort_boundaries> hook,
                                   uint64_t sample_bytes = 0);
  //! Whether rows equal to a boundary may be split across ranges. Fixed at construction. A
  //! cross-worker hook is asked for the same split inside this process's range.
  [[nodiscard]] op::split_equal_keys split_equal_keys() const noexcept { return _split_equal_keys; }
  //! The hook set by set_cross_worker_boundaries(), or null when this operator's sample stands
  //! alone.
  [[nodiscard]] cross_worker_sort_boundaries* cross_worker_boundaries() const noexcept
  {
    return _cross_worker_boundaries.get();
  }

  //! The hook's wake-up schedules this operator's pipeline under a work lease of @p lifecycle:
  //! it comes from a thread that does not hold the plan.
  void set_query_lifecycle(exec::query_lifecycle_registry& lifecycle);

  //! The pipeline the hook's wake-up schedules.
  void set_pipeline(std::shared_ptr<pipeline::sirius_pipeline> pipeline) override;

  //! With a hook the boundary tasks are owed, input or not, until the boundaries are made.
  [[nodiscard]] bool all_ports_empty() override;

  //! What the number of ranges is derived from besides the data size. Set while planning.
  void set_range_policy(sort_range_policy policy) noexcept { _range_policy = policy; }
  [[nodiscard]] sort_range_policy const& range_policy() const noexcept { return _range_policy; }

  //! Bytes of sorted runs waiting to be partitioned at which the pipeline producing them is
  //! given no further task (`input_backlogged()`); the range partitioning is then also scheduled
  //! ahead of that pipeline, so a run is cut as soon as it exists instead of waiting behind the
  //! sorts still queued. 0 (the default): plan order, and the producer is never held back.
  void set_input_backlog_bytes(std::size_t bytes) noexcept { _input_backlog_bytes = bytes; }
  [[nodiscard]] std::size_t input_backlog_bytes() const noexcept { return _input_backlog_bytes; }
  [[nodiscard]] bool runs_ahead_of_producer() const noexcept override
  {
    // Not with a cross-worker hook: there the runs wait for the other workers.
    return _input_backlog_bytes != 0 && !_cross_worker_boundaries;
  }

  //! Whether `input_backlog_bytes()` of runs are waiting while the producer is still running:
  //! the parked runs plus, at their average size, the producer's unfinished tasks. Never before
  //! the boundaries exist, when the runs wait for the sample and not for a task, and never with
  //! a cross-worker hook.
  [[nodiscard]] bool input_backlogged(std::string_view port_id) override;

  //! A boundary task is sized from the key rows it copies to the GPU and merges, and from its
  //! batch if it takes one. With a cross-worker hook, the task that makes the boundaries is sized
  //! from what the hook's make() holds (make_peak_bytes()). A boundary task leaves no record in the
  //! pipeline's memory history, which sizes the tasks that pass batches through: one without a
  //! batch has no input bytes, and the input of one with a batch excludes it.
  [[nodiscard]] std::size_t no_history_peak_memory_estimate(
    const input_stats& stats) const override;

  //! A device INT32 column holding @p indices.
  static std::unique_ptr<cudf::column> index_column(std::vector<int32_t> const& indices,
                                                    ::cuda::stream_ref stream,
                                                    ::cuda::mr::device_resource_ref mr);

  //! The row boundary @p i of @p parts is picked from, among @p rows rows that start at
  //! @p first: first + i * rows / parts.
  [[nodiscard]] static constexpr std::size_t evenly_spaced_row(std::size_t first,
                                                               std::size_t rows,
                                                               std::size_t i,
                                                               std::size_t parts) noexcept
  {
    return first + std::min(rows * i / parts, rows - 1);
  }

  //! Rows i * rows / parts of @p sorted for i in [1, parts), offset by @p first: parts - 1
  //! evenly spaced boundaries.
  static std::unique_ptr<cudf::table> evenly_spaced(cudf::table_view sorted,
                                                    cudf::size_type first,
                                                    cudf::size_type rows,
                                                    std::size_t parts,
                                                    ::cuda::stream_ref stream,
                                                    ::cuda::mr::device_resource_ref mr);

  //! The rows of a sorted table equal to one key: [first, past).
  struct equal_key_run {
    cudf::size_type first = 0;
    cudf::size_type past  = 0;
  };

  //! For each row of @p keys, the rows of @p sorted equal to it.
  static std::vector<equal_key_run> equal_key_runs(
    cudf::table_view sorted,
    cudf::table_view keys,
    std::vector<cudf::order> const& column_order,
    std::vector<cudf::null_order> const& null_precedence,
    ::cuda::stream_ref stream,
    ::cuda::mr::device_resource_ref mr);

  //! For each of the @p boundaries evenly_spaced() picks with the same @p first, @p rows and
  //! @p parts: how far through the rows equal to it the picked row sits, 0 for the first of them.
  //! Only the rows of @p sorted in [first, first + rows) count.
  static std::vector<double> equal_key_fractions(
    cudf::table_view sorted,
    cudf::size_type first,
    cudf::size_type rows,
    std::size_t parts,
    cudf::table_view boundaries,
    std::vector<cudf::order> const& column_order,
    std::vector<cudf::null_order> const& null_precedence,
    ::cuda::stream_ref stream,
    ::cuda::mr::device_resource_ref mr);

 private:
  //! Evenly spaced boundaries for @p num_parts partitions from this operator's own sorted
  //! @p sample_keys, with at most one partition per key row.
  sort_boundaries local_boundaries(cudf::table_view sample_keys,
                                   std::size_t num_parts,
                                   cucascade::memory::memory_space* space,
                                   ::cuda::stream_ref stream);

  //! Positions and order of the sort key columns, from @ref orders.
  struct key_order {
    std::vector<int> columns;
    std::vector<cudf::order> column_order;
    std::vector<cudf::null_order> null_precedence;
  };
  //! @throws not_implemented_exception for a key that is not a column reference.
  [[nodiscard]] key_order sort_key_order() const;

  //! The input the ranges are sized from.
  struct sample_summary {
    std::size_t batches    = 0;  //!< Batches the key rows come from.
    std::size_t rows       = 0;  //!< Rows of those batches.
    std::size_t bytes      = 0;  //!< Bytes of those batches.
    bool upstream_finished = false;
    bool complete_input    = false;
    //! Projected bytes of the whole input, while upstream is still running.
    std::optional<pipeline::data_size_estimate> projection;
  };
  //! Whether the boundary task may start on @p input: the input has ended, or a batch waits and
  //! key rows of sort_sample_bytes() of input were added. At 0 it waits for the end of the input.
  [[nodiscard]] bool boundary_input_ready(port const& input) const;

  struct range_sizing {
    std::size_t estimated_total_rows  = 0;
    std::size_t num_parts             = 1;
    std::size_t target_range_bytes    = 0;
    std::size_t estimated_total_bytes = 0;
    std::string_view est_source       = "observed";
    std::string_view rule = "single";  //!< The term of choose_sort_ranges() that decided.
    //! Whether the estimate is the planner's cardinality, which covers every worker of a
    //! distributed sort, scaled by the rows read.
    bool from_planner = false;
  };
  //! The number of ranges for the input @p summary describes.
  [[nodiscard]] range_sizing size_ranges(sample_summary const& summary,
                                         cucascade::memory::memory_space& space,
                                         ::cuda::stream_ref stream) const;

  //! Ends the boundary task with one range. @p stats holds what is known of the input; the range
  //! fields are set here.
  void set_boundaries_without_sample(range_sample_stats stats);
  //! Sets the boundaries from @p key_tables, each sorted and taken at @p stride.
  void set_boundaries(sample_summary const& summary,
                      range_sizing const& sizing,
                      key_order const& keys,
                      std::vector<cudf::table_view> const& key_tables,
                      std::size_t stride,
                      cucascade::memory::memory_space& space,
                      ::cuda::stream_ref stream);
  //! The first task with a cross-worker hook: gives the hook the sample in @p key_tables, each
  //! sorted and taken at @p stride. Ends in SHARED.
  void share_sample(sample_summary const& summary,
                    range_sizing const& sizing,
                    key_order const& keys,
                    std::vector<cudf::table_view> const& key_tables,
                    std::size_t stride,
                    cucascade::memory::memory_space& space,
                    ::cuda::stream_ref stream);
  //! The second task with a cross-worker hook: takes the boundaries the hook makes from every
  //! process's sample.
  void set_shared_boundaries(cucascade::memory::memory_space& space, ::cuda::stream_ref stream);

  //! Whether this operator's boundaries may carry equal-key fractions, its own or a cross-worker
  //! hook's.
  [[nodiscard]] bool equal_key_fractions_enabled() const noexcept
  {
    return _split_equal_keys == op::split_equal_keys::yes;
  }

  [[nodiscard]] BoundaryState boundary_state() const noexcept
  {
    return _boundary_state.load(std::memory_order_acquire);
  }

  //! Nominates this operator's pipeline for a task from a thread that does not hold the plan.
  struct pipeline_wake;

  //! See key_sample().
  std::shared_ptr<sort_key_sample> _key_sample = std::make_shared<sort_key_sample>();

  //! See range_layout().
  std::shared_ptr<sort_range_layout> _layout = std::make_shared<sort_range_layout>();

  //! What share_sample() learned of this process's sample, kept for the task that makes the
  //! boundaries.
  range_sample_stats _shared_sample_stats;

  op::split_equal_keys _split_equal_keys;

  //! Number of leading sort keys used for range boundaries; unset means all keys.
  std::optional<std::size_t> _boundary_key_count;

  //! See BoundaryState. get_next_task_input_data() claims a boundary task (SHARING, SCHEDULED)
  //! under the task-creation lock; execute() ends it (SHARED, DONE). On OOM the state stays
  //! claimed, so the rescheduled task retries while task_creator spawns no duplicate.
  std::atomic<BoundaryState> _boundary_state{BoundaryState::NOT_DONE};

  //! See sort_sample_bytes() (from sirius_config operator_params)
  uint64_t _sort_sample_bytes = config::DEFAULT_SORT_SAMPLE_BYTES;

  //! Override for max partition bytes (0 = use GPU memory fraction)
  size_t _max_partition_bytes_override = 0;

  //! Fraction of available GPU memory per partition (from sirius_config operator_params)
  double _max_partition_memory_fraction = config::DEFAULT_MAX_SORT_PARTITION_MEMORY_FRACTION;

  //! See set_cross_worker_boundaries().
  std::shared_ptr<cross_worker_sort_boundaries> _cross_worker_boundaries;
  sort_range_policy _range_policy{};
  std::size_t _input_backlog_bytes = 0;

  //! With a backlog limit, asks the task creator for this operator's next task: the request
  //! that restarts a producer held back by `input_backlogged()`.
  void schedule_next_task();
  //! What the hook calls when every process's sample is in.
  std::shared_ptr<pipeline_wake> _wake;
};

}  // namespace op
}  // namespace sirius
