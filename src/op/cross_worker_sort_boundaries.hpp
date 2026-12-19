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

#include "exchange/messages.hpp"
#include "telemetry/data_batch_probe.hpp"

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <cuda/stream>

#include <cstddef>
#include <functional>
#include <memory>
#include <vector>

namespace sirius::op {

//! Partition boundaries of a sort.
struct sort_boundaries {
  std::size_t num_partitions = 1;
  //! Rows of the sort key columns, the keys of the num_partitions - 1 boundaries; null for one
  //! partition. One row for each boundary in order, unless rows says which row each one is.
  std::unique_ptr<cudf::table> table;
  //! Fraction of rows equal to each boundary that precede it; empty means all zero.
  std::vector<double> equal_key_fractions;
  //! For each boundary, the row of the table that is its key. Empty when the table holds one row
  //! for each boundary. Set when several boundaries cut the rows equal to one key at different
  //! fractions: the key is then held once, however many boundaries share it.
  std::vector<cudf::size_type> rows;
};

/**
 * @brief Takes a SORT_SAMPLE's partition boundaries from the samples of every process that runs
 * the same sort, whose inputs hold the rest of its rows.
 *
 * The operator asks in two tasks, so that no thread waits for another process. The first gives
 * this process's sample (share()). The second makes the boundaries (make()), and is created once
 * every process has given its sample (ready()). With one set, the first task runs even with no
 * input, since the other processes wait for this one's part.
 */
class cross_worker_sort_boundaries {
 public:
  virtual ~cross_worker_sort_boundaries() = default;

  struct request {
    //! Evenly spaced key rows of this process's sorted sample; no columns with no input.
    cudf::table_view sample_keys;
    std::size_t sample_bytes = 0;
    //! The bytes the operator samples before it asks, 0 for all its input; a smaller sample_bytes
    //! is a short input.
    std::size_t target_sample_bytes = 0;
    //! Partitions suggested by the local input, used to size its key summary.
    std::size_t num_parts = 1;
    telemetry::batch_telemetry_info telemetry;
    //! Whether make() may cut inside the rows equal to a boundary: it then returns
    //! sort_boundaries::equal_key_fractions.
    bool split_equal_keys = false;
    //! The bytes and rows this process's input is estimated at. A planner estimate counts every
    //! process's rows and is given apart, so the processes count it once. Used only with
    //! split_equal_keys: the planner distributes no other sort.
    exchange::input_estimate input{};
    //! The bytes this process wants in one of its ranges, 0 for no limit.
    std::size_t target_range_bytes = 0;
    //! The rows the plan estimates for the sort over every process, as the planner gave them and
    //! not scaled by anything this process measured; 0 for none. Every process plans the same
    //! sort, so each knows this without being told.
    std::uint64_t plan_rows = 0;
  };

  /**
   * @brief Gives this process's sample to every process, without waiting for theirs.
   *
   * Runs again when the task is retried (an OOM): a retry must not give a second time.
   */
  virtual void share(request const& request, ::cuda::stream_ref stream) = 0;

  //! Whether make() will not wait: every process has shared its sample, or the sharing failed.
  [[nodiscard]] virtual bool ready() const = 0;

  //! @p wake is called, from any thread, each time ready() may have turned true after share() has
  //! returned. Set while planning.
  virtual void on_ready(std::function<void()> wake) = 0;

  //! Throws what made the sharing fail, if it failed. Asked once ready(), before the task that
  //! calls make() is created: a failure needs no GPU task, so it waits for no memory.
  virtual void throw_if_failed() const = 0;

  //! GPU bytes make() takes from its task's reservation at its peak, at most, from the samples
  //! shared so far: what sizes the task that calls it. 0 before share(), once make() has returned,
  //! and when the sharing failed.
  [[nodiscard]] virtual std::size_t make_peak_bytes() const = 0;

  /**
   * @brief This process's boundaries, from every process's sample. Asked once ready().
   *
   * Runs again when the task is retried (an OOM), until it has returned.
   *
   * @throws what made the sharing fail.
   */
  virtual sort_boundaries make(::cuda::stream_ref stream) = 0;
};

}  // namespace sirius::op
