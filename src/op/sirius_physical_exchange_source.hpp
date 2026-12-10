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
#include "op/sirius_physical_operator.hpp"

#include <functional>
#include <memory>
#include <set>

namespace sirius::exchange {
class exchange_service;
}

namespace sirius::exec {
class query_lifecycle_registry;
}

namespace sirius::op {

/**
 * @brief The receiving half of an exchange: starts a pipeline with the batches every sending
 * worker sent on its stream.
 *
 * Its child is the stream's EXCHANGE_SINK on this worker. That sink's pipeline wires a port into
 * this operator that carries no data: it lets the task creator's hint walk reach this worker's own
 * producers while the source waits, and keeps this pipeline open until they finish.
 *
 * Unordered, each batch becomes a task as it arrives. Ordered, nothing is released until every
 * sender has ended; then everything goes out as one task, by sender worker and within a sender by
 * batch number, which is what a gather after a range-partitioned sort needs: worker i holds the
 * i-th range, and its sink numbers its batches by MERGE_SORT's positions (exchange_spec::ordered),
 * or in send order when they carry none.
 *
 * Either way arrivals wait in the repository of the sink's port (see set_query_lifecycle), where
 * they can be spilled. An ordered gather's batch is there at partition = sender worker, position =
 * batch number.
 *
 * The stream ends once every expected sender has ended. A failed exchange surfaces as the
 * exception of the next task this source hands out.
 */
class sirius_physical_exchange_source : public sirius_physical_operator {
 public:
  static constexpr SiriusPhysicalOperatorType TYPE = SiriusPhysicalOperatorType::EXCHANGE_SOURCE;

  /// @param senders The workers that send on @p stream: every worker, or none on a worker a gather
  ///        does not target.
  /// @param ordered Release by (worker, batch number) once every sender has ended.
  sirius_physical_exchange_source(duckdb::vector<sirius::logical_type> types,
                                  std::size_t estimated_cardinality,
                                  std::shared_ptr<exchange::exchange_service> service,
                                  exchange::stream_id stream,
                                  std::set<exchange::worker_t> senders,
                                  bool ordered);

  /// For a plan whose host says how many workers send on @p stream but not which: a batch from any
  /// worker is taken, and the stream ends once @p sender_count workers have ended it.
  [[nodiscard]] static std::unique_ptr<sirius_physical_exchange_source> with_sender_count(
    duckdb::vector<sirius::logical_type> types,
    std::size_t estimated_cardinality,
    std::shared_ptr<exchange::exchange_service> service,
    exchange::stream_id stream,
    std::size_t sender_count,
    bool ordered);

  ~sirius_physical_exchange_source() override;

  [[nodiscard]] exchange::stream_id stream() const noexcept { return _stream; }
  [[nodiscard]] bool ordered() const noexcept;

  /// Arrivals land in this source's port repository, where they can be spilled, only while
  /// @p lifecycle grants this query work; once it stops, arrivals are dropped. Without one they
  /// stay outside any repository: unordered in a private queue, ordered in a private map by
  /// (sender worker, batch number).
  void set_query_lifecycle(exec::query_lifecycle_registry& lifecycle);

  /// Where to make the one empty batch handed on when the stream ends having brought nothing.
  void set_memory_space(cucascade::memory::memory_space& gpu);

  /// Hands out nothing until @p open returns true, for a consumer that needs something this worker
  /// makes first: SORT_PARTITION cuts by boundaries its SORT_SAMPLE makes, and another worker may
  /// send rows before this one has them. What arrives meanwhile is kept as usual. A failed
  /// exchange is still handed on at once. Set while planning. Whatever opens the gate must be a
  /// task of this worker's producer pipeline: its completion schedules this source, which is when
  /// the gate is looked at again.
  void hold_until(std::function<bool()> open);

  /// Binds the port's repository, which is wired by now, and moves what has arrived to it, so
  /// arrivals can spill before the task creator first asks for a task. Once the repository is
  /// bound, a closed gate suppresses batch wake-ups. Errors and the last sender's end always
  /// schedule this source, under a query work lease when there is one.
  void set_pipeline(std::shared_ptr<pipeline::sirius_pipeline> pipeline) override;

  bool is_source() const override { return true; }

  /// Also ends its pipeline under MERGE_AGGREGATE / MERGE_TOP_N, which otherwise rely on their
  /// partial child being a sink: pipelined behind this source, a merge would run once per
  /// arriving batch instead of once over every worker's partials.
  bool is_sink() const override;

  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override;

  /// The sink's port is a dependency, not a barrier.
  [[nodiscard]] MemoryBarrierType input_barrier_for(
    sirius_physical_operator const& producer) const override;

  /// READY with a batch to hand out once the gate of hold_until() is open, or with an error;
  /// else WAITING on this worker's unfinished producer; else nothing until an arrival schedules it.
  [[nodiscard]] std::optional<task_creation_hint> get_next_task_hint() override;

  /// Nothing queued and nothing more to come from any sender. With the base check that this
  /// worker's producer pipeline finished, this is what ends the pipeline.
  [[nodiscard]] bool all_ports_empty() override;

  /// @throws the exchange's error.
  std::unique_ptr<operator_data> get_next_task_input_data() override;

  std::unique_ptr<operator_data> execute(const operator_data& input,
                                         ::cuda::stream_ref stream) override;

  [[nodiscard]] std::size_t no_history_peak_memory_estimate(
    const input_stats& stats) const override;

 private:
  struct state;
  struct receiver;

  sirius_physical_exchange_source(duckdb::vector<sirius::logical_type> types,
                                  std::size_t estimated_cardinality,
                                  std::shared_ptr<exchange::exchange_service> service,
                                  exchange::stream_id stream,
                                  std::shared_ptr<state> state);

  /// Keeps arrivals in the port's repository from now on. Under the state mutex.
  void bind_repository();

  std::shared_ptr<exchange::exchange_service> _service;
  exchange::stream_id _stream;
  std::shared_ptr<state> _state;
  /// See hold_until(); none: always open.
  std::function<bool()> _open;
};

}  // namespace sirius::op
