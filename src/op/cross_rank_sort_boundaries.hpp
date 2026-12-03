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

#include "telemetry/data_batch_probe.hpp"

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>

namespace sirius::op {

//! Partition boundaries of a sort.
struct sort_boundaries {
  std::size_t num_partitions = 1;
  //! num_partitions - 1 rows of the sort key columns; null for one partition.
  std::unique_ptr<cudf::table> table;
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
class cross_rank_sort_boundaries {
 public:
  virtual ~cross_rank_sort_boundaries() = default;

  struct request {
    //! Key rows of this process's sorted sample; no columns with no input.
    cudf::table_view sample_keys;
    std::size_t sample_bytes = 0;
    //! The bytes the operator samples before it asks, 0 for all its input; a smaller sample_bytes
    //! is a short input.
    std::size_t target_sample_bytes = 0;
    //! Partitions this process keeps, at most.
    std::size_t num_parts = 1;
    telemetry::batch_telemetry_info telemetry;
    //! rows_through[j]: the input rows that rows 0 to j of sample_keys stand for. Empty when
    //! every row stands for as many.
    std::span<std::uint64_t const> rows_through;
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
