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

#include "duckdb/planner/bound_query_node.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_order.hpp"
#include "op/sort_range_layout.hpp"

#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace sirius {
namespace op {

// Each slice retains its range index even when other ranges are empty.
class sort_partition_output : public pipelineable_operator_data {
 public:
  sort_partition_output(std::vector<std::shared_ptr<cucascade::data_batch>> batches,
                        std::vector<std::size_t> partitions)
    : pipelineable_operator_data(std::move(batches)), partitions(std::move(partitions))
  {
  }
  std::unique_ptr<pipelineable_operator_data> with_batches_preserving_rows(
    std::vector<std::shared_ptr<cucascade::data_batch>> batches) const override
  {
    auto result = std::make_unique<sort_partition_output>(std::move(batches), partitions);
    result->adopt_row_identity(*this);
    return result;
  }
  std::vector<std::size_t> partitions;
};

/**
 * @brief Cuts the sorted batches of a task on the range boundaries of its sort_range_layout.
 *
 * A task with one input batch leaves one slice of it per range. A task with several (behind a
 * range exchange whose source hands out groups, see
 * sirius_physical_exchange_source::group_batches()) leaves, per range, the rows of all its
 * batches sorted as one run: a range then reaches MERGE_SORT as one run per group, not one per
 * batch, and the runs are large enough to be compressed when they are spilled. A run is at most
 * kMaxRunBytes, so a range that takes most of a group leaves several. A retried task leaves one
 * run per slice, which needs no concatenation and no second sort.
 */
class sirius_physical_sort_partition : public sirius_physical_operator {
 public:
  /// Most decoded bytes, as estimated from the average row of each input batch, of one run built
  /// from several batches.
  static constexpr std::size_t kMaxRunBytes = std::size_t{512} << 20;
  /// Most characters of one string column of such a run: what a cuDF string column with 32-bit
  /// offsets holds.
  static constexpr std::size_t kMaxRunStringBytes =
    static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max());

  /// One input batch's slice of a range, as run planning sees it.
  struct run_piece {
    std::size_t bytes = 0;  ///< decoded bytes at the average row size of its batch
    std::size_t rows  = 0;
    /// Characters of each string column, in column order; empty when they were not measured.
    std::vector<std::size_t> string_bytes;
  };

  /**
   * @brief Groups the pieces of one range into runs, in order.
   *
   * A run ends before a piece that would take it past @p max_bytes, past cuDF's row limit, or
   * past @p max_string_bytes in one string column. The average row size says little about one
   * range's strings, so the string limit counts measured characters. A piece larger than a limit
   * is a run of its own. With @p separate every piece is a run.
   *
   * Pure function of its arguments; exposed for tests.
   *
   * @return The number of pieces in each run.
   */
  [[nodiscard]] static std::vector<std::size_t> plan_runs(
    std::vector<run_piece> const& pieces,
    bool separate,
    std::size_t max_bytes        = kMaxRunBytes,
    std::size_t max_string_bytes = kMaxRunStringBytes);

  /// The character bytes of each string column of @p table, in column order, in each slice
  /// [cuts[i], cuts[i + 1]) of its rows: one read of the offsets at the cuts per column.
  [[nodiscard]] static std::vector<std::vector<std::size_t>> string_bytes_by_slice(
    cudf::table_view const& table,
    std::vector<cudf::size_type> const& cuts,
    ::cuda::stream_ref stream,
    ::cuda::mr::device_resource_ref mr);

  struct range_size {
    std::size_t rows   = 0;
    std::size_t bytes  = 0;
    std::size_t slices = 0;
  };

  [[nodiscard]] std::vector<range_size> get_range_sizes() const
  {
    std::lock_guard lock(_range_sizes_mutex);
    return _range_sizes;
  }

  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }

  static constexpr const SiriusPhysicalOperatorType TYPE =
    SiriusPhysicalOperatorType::SORT_PARTITION;

 public:
  sirius_physical_sort_partition(sirius_physical_order* order_by);

  sirius_physical_sort_partition(duckdb::vector<sirius::logical_type> types,
                                 duckdb::vector<duckdb::BoundOrderByNode> orders,
                                 duckdb::vector<std::size_t> projections_p,
                                 std::size_t estimated_cardinality);

  //! Order specification (copied from ORDER_BY)
  duckdb::vector<duckdb::BoundOrderByNode> orders;
  duckdb::vector<std::size_t> projections;

 public:
  // Source interface
  bool is_source() const override { return true; }

 public:
  // Sink interface
  bool is_sink() const override { return true; }

 public:
  std::unique_ptr<operator_data> execute(const operator_data& input_data,
                                         ::cuda::stream_ref stream) override;

  //! The layout to cut batches by. With none, and until it is ready, every batch stays whole in
  //! partition 0, except that a batch which arrives before a cross-worker layout is ready is an
  //! error. Set while planning. This operator frees the layout's boundary rows when its pipeline
  //! ends.
  void set_range_layout(std::shared_ptr<sort_range_layout> layout) { _layout = std::move(layout); }

  [[nodiscard]] std::shared_ptr<sort_range_layout> const& range_layout() const noexcept
  {
    return _layout;
  }

  void sink(const operator_data& output, ::cuda::stream_ref stream) override;
  void on_finalize_operator() override;

 private:
  std::shared_ptr<sort_range_layout> _layout;
  std::once_flag _initialize_partitions;
  mutable std::mutex _range_sizes_mutex;
  std::vector<range_size> _range_sizes;
  /// Tasks that cut their input, and the batches they cut and the runs they left; logged when
  /// the operator ends.
  std::atomic<std::uint64_t> _tasks{0};
  std::atomic<std::uint64_t> _cut_batches{0};
  std::atomic<std::uint64_t> _runs{0};
};

}  // namespace op
}  // namespace sirius
