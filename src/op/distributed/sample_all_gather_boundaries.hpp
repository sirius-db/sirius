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
#include "op/cross_rank_sort_boundaries.hpp"

#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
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
 * @brief A SORT_SAMPLE's boundaries on one rank of a range exchange, from every rank's sample.
 *
 * Every rank shares an evenly spaced summary of its sample, and merges all of them in rank order,
 * so every rank holds the same global sample. From it each derives the same world size minus one
 * boundaries for the range exchange after the SORT_SAMPLE, and its own partition boundaries from
 * the part of the sample inside its range. Every rank takes part, one with no input included.
 *
 * No thread waits for another rank: share() sends this rank's summary and returns, and the
 * summaries of the others are kept as they arrive. A query that fails on any rank fails the
 * gather on every rank. So does a rank that has not shared `timeout` after this one did: a rank
 * that died says nothing, and the transport's stall timeout counts only while it has work in
 * flight.
 *
 * distribute_plan() sets it on the plan's SORT_SAMPLE.
 */
class sample_all_gather_boundaries final : public cross_rank_sort_boundaries {
 public:
  //! Rows of each rank's sample summary, at most, unless its partitions need more.
  static constexpr std::size_t distributed_summary_rows = 1024;
  //! Sample rows each of a rank's partitions gets from the global sample.
  static constexpr std::size_t summary_rows_per_partition = 32;
  //! all_gather's default: the sort cannot go on without every rank's sample.
  static constexpr std::chrono::milliseconds default_timeout{std::chrono::minutes{10}};

  /**
   * @param stream The all-gather's stream id, the same on every rank.
   * @param gpu Where gathered summaries are merged.
   * @param column_order The order of each sort key column.
   * @param set_exchange_boundaries Receives the range exchange's boundaries.
   * @param timeout The query fails when a rank has not shared its sample this long after this
   * rank did.
   */
  sample_all_gather_boundaries(
    std::shared_ptr<exchange::exchange_service> service,
    exchange::stream_id stream,
    cucascade::memory::memory_space& gpu,
    std::vector<cudf::order> column_order,
    std::vector<cudf::null_order> null_precedence,
    std::function<void(std::shared_ptr<cudf::table const>)> set_exchange_boundaries,
    std::chrono::milliseconds timeout = default_timeout);
  ~sample_all_gather_boundaries() override;

  //! Sends a summary of the request's sample (sorted, possibly empty) to every rank; this rank
  //! keeps up to request.num_parts partitions.
  void share(request const& request, ::cuda::stream_ref stream) override;

  //! Every rank's summary has arrived, or the exchange has failed.
  [[nodiscard]] bool ready() const override;

  void on_ready(std::function<void()> wake) override;

  //! Sets the range exchange's boundaries and returns this rank's, from the global sample.
  sort_boundaries make(::cuda::stream_ref stream) override;

  //! Whether the gathered samples are still held: from share() until make() has returned its
  //! boundaries.
  [[nodiscard]] bool holds_gathered_samples() const;

 private:
  //! What make() does with the summaries: sets the range exchange's boundaries and returns this
  //! rank's, from @p gathered.
  sort_boundaries boundaries_from(
    std::vector<std::shared_ptr<::cucascade::data_batch>> const& gathered,
    std::size_t num_parts,
    telemetry::batch_telemetry_info const& telemetry,
    ::cuda::stream_ref stream);

  std::shared_ptr<exchange::exchange_service> _service;
  exchange::stream_id _stream;
  cucascade::memory::memory_space* _gpu;
  std::vector<cudf::order> _column_order;
  std::vector<cudf::null_order> _null_precedence;
  std::function<void(std::shared_ptr<cudf::table const>)> _set_exchange_boundaries;
  std::chrono::milliseconds _timeout;
  std::function<void()> _wake;
  //! From share()'s request, for make().
  std::size_t _num_parts = 1;
  telemetry::batch_telemetry_info _telemetry;

  //! Guards the members below: the task creator asks ready() while a task shares or makes.
  mutable std::mutex _mutex;
  //! Every rank's summary, kept from share() until make() returns its boundaries: an OOM retry of
  //! that task needs them, since the peers will not gather on that stream again. Released then,
  //! since this hook lives as long as the plan.
  std::unique_ptr<exchange::pending_all_gather> _gather;
  //! This rank has begun to send its summary.
  bool _share_entered = false;
  //! make() has returned its boundaries.
  bool _made = false;
};

}  // namespace sirius::op
