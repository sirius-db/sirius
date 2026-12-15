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

#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius::op {

/**
 * @brief How one sort cuts its rows into ranges: the partitions of this process and, in a
 * distributed sort, the share of each process.
 *
 * The planner hands one layout to every operator of the sort that needs it. SORT_SAMPLE's boundary
 * task writes it. SORT_PARTITION and the range EXCHANGE_SINK read it, and hold no operator to do
 * so.
 *
 * The boundary task sets the exchange boundaries first, when the sort has them, and the partitions
 * last. From then on ready() is true, and the partition count, the equal-key fractions, which
 * row each boundary reads its key from, the statistics and the exchange boundaries do not change.
 * Two things still do: the input batch count rises as SORT_SAMPLE takes the remaining batches,
 * and release_partition_boundaries() frees the boundary rows.
 */
class sort_range_layout {
 public:
  //! How the partitions were chosen, for the `Sort ranges:` log line.
  struct stats {
    bool complete_input               = false;
    std::size_t sample_batches        = 0;
    std::size_t sample_rows           = 0;
    std::size_t sample_key_rows       = 0;
    std::size_t sample_stride         = 1;
    std::size_t sample_bytes          = 0;
    std::size_t estimated_total_bytes = 0;
    std::string_view est_source       = "planner";
    std::size_t target_range_bytes    = 0;
    std::size_t num_ranges            = 1;
    // Unset if counting failed with an error the task would retry on.
    std::optional<std::size_t> repeated_boundaries = 0;
    bool split_equal_keys                          = false;
    std::size_t split_boundaries                   = 0;
  };

  //! Marks the layout of a sort whose partitions are made from every process's sample. The range
  //! exchange's source then holds every batch until the partitions are set, so SORT_PARTITION
  //! rejects one that arrives earlier. Set while planning.
  void set_cross_worker(bool cross_worker) noexcept { _cross_worker = cross_worker; }

  //! See set_cross_worker().
  [[nodiscard]] bool cross_worker() const noexcept { return _cross_worker; }

  //! What routes the rows of a distributed sort to its processes.
  struct exchange_cuts {
    //! One row less than there are processes, of the sort key columns. Null outside a distributed
    //! sort, and when no process has rows.
    std::shared_ptr<cudf::table const> boundaries;
    //! For each boundary, the fraction of the rows equal to it that go to the lower process.
    //! Empty means all zero.
    std::vector<double> equal_key_fractions;
  };

  //! Sets the rows that separate the processes of a distributed sort, and how each cuts the rows
  //! equal to it: see exchange_cuts. Set again by a retried boundary task.
  void set_exchange_boundaries(std::shared_ptr<cudf::table const> boundaries,
                               std::vector<double> equal_key_fractions = {})
  {
    std::lock_guard lock{_exchange_mutex};
    _exchange = {std::move(boundaries), std::move(equal_key_fractions)};
  }

  /**
   * @brief Sets this process's partitions and makes the layout ready.
   *
   * @param num_partitions The partitions the rows are cut into, at least 1.
   * @param boundaries The boundary keys, as rows of the sort key columns: num_partitions - 1 rows
   * when boundary_rows is empty; null for one partition.
   * @param equal_key_fractions Fraction of rows equal to each boundary that precede it; empty
   * means all zero.
   * @param chosen How the partitions were chosen.
   * @param boundary_rows For each of the num_partitions - 1 boundaries, the row of boundaries that
   * is its key, so boundaries with one key share its row. Empty when boundaries holds one row for
   * each boundary in order.
   * @throws std::logic_error on a layout that is ready.
   */
  void set_partitions(std::size_t num_partitions,
                      std::unique_ptr<cudf::table> boundaries,
                      std::vector<double> equal_key_fractions,
                      stats const& chosen,
                      std::vector<cudf::size_type> boundary_rows = {})
  {
    if (ready()) {
      throw std::logic_error("[sort_range_layout::set_partitions] the layout is already set");
    }
    _num_partitions       = num_partitions;
    _partition_boundaries = std::move(boundaries);
    _equal_key_fractions  = std::move(equal_key_fractions);
    _boundary_rows        = std::move(boundary_rows);
    _stats                = chosen;
    _ready.store(true, std::memory_order_release);
  }

  //! Counts batches of the sort's input as the boundary operator takes them.
  void add_input_batches(std::uint64_t batches) noexcept
  {
    _input_batches.fetch_add(batches, std::memory_order_relaxed);
  }

  //! Whether the partitions are set. Read partition_boundaries(), equal_key_fractions(),
  //! boundary_rows() and sample_stats() only once this is true.
  [[nodiscard]] bool ready() const noexcept { return _ready.load(std::memory_order_acquire); }

  //! 1 until the layout is ready. May be called at any time.
  [[nodiscard]] std::size_t num_partitions() const noexcept
  {
    return ready() ? _num_partitions : 1;
  }

  //! Null with one partition, and after release_partition_boundaries().
  [[nodiscard]] cudf::table const* partition_boundaries() const noexcept
  {
    return _partition_boundaries.get();
  }

  [[nodiscard]] std::vector<double> const& equal_key_fractions() const noexcept
  {
    return _equal_key_fractions;
  }

  //! For each boundary, the row of partition_boundaries() that is its key. Empty when that table
  //! holds one row for each boundary in order.
  [[nodiscard]] std::vector<cudf::size_type> const& boundary_rows() const noexcept
  {
    return _boundary_rows;
  }

  [[nodiscard]] stats const& sample_stats() const noexcept { return _stats; }

  [[nodiscard]] std::uint64_t input_batches() const noexcept
  {
    return _input_batches.load(std::memory_order_relaxed);
  }

  //! The exchange boundaries and their equal-key fractions, as one call set them.
  [[nodiscard]] exchange_cuts exchange() const
  {
    std::lock_guard lock{_exchange_mutex};
    return _exchange;
  }

  //! Frees the partition boundary rows. Call once no task reads them.
  void release_partition_boundaries() noexcept { _partition_boundaries.reset(); }

 private:
  bool _cross_worker = false;
  std::atomic<bool> _ready{false};
  std::size_t _num_partitions = 1;
  std::unique_ptr<cudf::table> _partition_boundaries;
  std::vector<double> _equal_key_fractions;
  std::vector<cudf::size_type> _boundary_rows;
  stats _stats;
  std::atomic<std::uint64_t> _input_batches{0};

  mutable std::mutex _exchange_mutex;
  exchange_cuts _exchange;
};

}  // namespace sirius::op
