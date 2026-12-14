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

#include "exchange/transport.hpp"
#include "op/cross_worker_sort_boundaries.hpp"
#include "op/distributed/sort_range_sizing.hpp"

#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

namespace cucascade {
class data_batch;
namespace memory {
class memory_space;
}
}  // namespace cucascade

namespace sirius::exchange {
class exchange_service;
class pending_all_gather;
}  // namespace sirius::exchange

namespace sirius::op {

/**
 * @brief A SORT_SAMPLE's boundaries on one worker of a range exchange, from every worker's sample.
 *
 * Every worker shares an evenly spaced summary of its sample, and merges all of them in worker
 * order, so every worker holds the same global sample. From it each derives the same world size
 * minus one boundaries for the range exchange after the SORT_SAMPLE, and its own partition
 * boundaries from the part of the sample inside its range. Every worker takes part, one with no
 * input included.
 *
 * When the request asks to split equal keys, every boundary comes with the fraction of the rows
 * equal to it that precede it, so a key with many rows is cut across the workers and across each
 * worker's partitions. A worker's range of the global sample is then its equal share of it, which
 * may start or end inside the rows of one key, and inside one sample row. Every cut is placed by
 * its rank in the global sample: an exchange boundary at i / workers of it, a worker's own
 * boundaries evenly between the two ends of its range. So a sample with fewer rows than workers,
 * whose boundaries are then one row several times over, still gives every worker an equal share,
 * and a worker whose range starts inside a row counts only its part of that row. A key the sample
 * holds once gets no fraction when the range has fine_rows_per_range sample rows for each part.
 * An equal share of the sample is an equal share of the rows only when the workers read about the
 * same amount: a summary is not sized by what its worker read, so a sample row of a worker that
 * read more stands for more of the input.
 *
 * No thread waits for another worker: share() sends this worker's summary and returns, and the
 * summaries of the others are kept as they arrive. A query that fails on any worker fails the
 * gather on every worker. So does a summary, or the end that follows it, that has not arrived here
 * `timeout` after this worker began to share: a worker that died says nothing, and the transport's
 * stall timeout counts only while it has work in flight.
 *
 * distribute_plan() sets it on the plan's SORT_SAMPLE.
 */
class sample_all_gather_boundaries final : public cross_worker_sort_boundaries {
 public:
  //! Rows of each worker's sample summary, at most, unless its partitions need more.
  static constexpr std::size_t distributed_summary_rows = 1024;
  //! Sample rows each of a worker's partitions gets from the global sample.
  static constexpr std::size_t summary_rows_per_partition = 32;
  //! A range whose parts each hold at least this many rows of the global sample is cut before a
  //! key the sample holds once, with no fraction: the rows equal to such a key are a small part of
  //! a range, and a cut with no fraction needs no second search of each batch. Half of
  //! summary_rows_per_partition, since a worker that keeps more partitions than the others gets
  //! fewer rows for each.
  static constexpr std::size_t fine_rows_per_range = summary_rows_per_partition / 2;
  //! Receives the range exchange's boundaries and, for each, the fraction of the rows equal to it
  //! that go to the lower worker; no fractions when every such row goes to the higher one.
  using set_exchange_boundaries_fn =
    std::function<void(std::shared_ptr<cudf::table const>, std::vector<double>)>;
  //! all_gather's default: the sort cannot go on without every worker's sample.
  static constexpr std::chrono::milliseconds default_timeout{std::chrono::minutes{10}};

  /**
   * @param stream The all-gather's stream id, the same on every worker.
   * @param gpu Where gathered summaries are merged.
   * @param column_order The order of each sort key column.
   * @param set_exchange_boundaries Receives the range exchange's boundaries and their equal-key
   * fractions.
   * @param timeout The query fails when every worker's summary and end have not arrived here this
   * long after share() began to send this worker's. Each worker counts from its own share(), and
   * a summary sent in time but delivered late is late.
   */
  sample_all_gather_boundaries(std::shared_ptr<exchange::exchange_service> service,
                               exchange::stream_id stream,
                               cucascade::memory::memory_space& gpu,
                               std::vector<cudf::order> column_order,
                               std::vector<cudf::null_order> null_precedence,
                               set_exchange_boundaries_fn set_exchange_boundaries,
                               std::chrono::milliseconds timeout = default_timeout);
  ~sample_all_gather_boundaries() override;

  //! Sends a summary of the request's sample (sorted, possibly empty) to every worker; this worker
  //! supplies its byte target for the ranges it receives.
  void share(request const& request, ::cuda::stream_ref stream) override;

  //! Every worker's summary has arrived, or the exchange has failed.
  [[nodiscard]] bool ready() const override;

  void on_ready(std::function<void()> wake) override;

  void throw_if_failed() const override;

  //! Upper bound on the allocations in make():
  //! - the summaries that landed off the GPU, which it copies to it. Not where the GPU tracks
  //!   reservations per stream: the copy is then charged outside the task's reservation.
  //! - the merged sample, when more than one worker sent a summary.
  //! - the range exchange's boundaries. It takes world - 1 rows, so a sample with fewer rows
  //!   gives a row more than once.
  //! - this worker's own boundaries, when it keeps more than one partition. With the split a
  //!   sample row can be the key of several of them and is held once: see size_own_sort_ranges()
  //!   for the initial count. Until the exchange cuts exist, allow all sender rows here.
  [[nodiscard]] std::size_t make_peak_bytes() const override;

  //! Sets the range exchange's boundaries and returns this worker's, from the global sample.
  sort_boundaries make(::cuda::stream_ref stream) override;

  //! Whether the gathered samples are still held: from share() until make() has returned its
  //! boundaries.
  [[nodiscard]] bool holds_gathered_samples() const;

 private:
  struct range_counts {
    std::size_t own;
    std::size_t max_received;
    std::uint64_t unobserved_plan_rows;
  };
  [[nodiscard]] range_counts count_ranges(std::span<exchange::input_estimate const> inputs,
                                          std::size_t sample_rows) const;

  //! Fraction of each sender's summary routed between this worker's exchange cuts.
  [[nodiscard]] std::vector<double> routed_fractions(std::span<cudf::table_view const> summaries,
                                                     cudf::table_view exchange_keys,
                                                     std::span<double const> exchange_fractions,
                                                     ::cuda::stream_ref stream) const;

  //! What make() does with the summaries: sets the range exchange's boundaries and returns this
  //! worker's ranges from the key interval it receives.
  sort_boundaries boundaries_from(
    std::vector<std::shared_ptr<::cucascade::data_batch>> const& gathered,
    std::span<exchange::input_estimate const> inputs,
    range_counts counts,
    telemetry::batch_telemetry_info const& telemetry,
    ::cuda::stream_ref stream);

  std::shared_ptr<exchange::exchange_service> _service;
  exchange::stream_id _stream;
  cucascade::memory::memory_space* _gpu;
  std::vector<cudf::order> _column_order;
  std::vector<cudf::null_order> _null_precedence;
  set_exchange_boundaries_fn _set_exchange_boundaries;
  std::chrono::milliseconds _timeout;
  std::function<void()> _wake;
  //! From share()'s request, for make(). _num_parts is the count this worker's own sizing chose,
  //! _input its estimate of its input and _plan_rows the plan's rows for every worker. The last
  //! two are empty for a sort that keeps equal keys together.
  std::size_t _num_parts = 1;
  exchange::input_estimate _input{};
  std::uint64_t _plan_rows        = 0;
  bool _split_equal_keys          = false;
  std::size_t _target_range_bytes = 0;
  telemetry::batch_telemetry_info _telemetry;

  //! Guards the members below: the task creator asks ready() while a task shares or makes.
  mutable std::mutex _mutex;
  //! Every worker's summary, kept from share() until make() returns its boundaries: an OOM retry of
  //! that task needs them, since the peers will not gather on that stream again. Released then,
  //! since this hook lives as long as the plan.
  std::unique_ptr<exchange::pending_all_gather> _gather;
  //! This worker has begun to send its summary.
  bool _share_entered = false;
  //! make() has returned its boundaries.
  bool _made = false;
};

}  // namespace sirius::op
