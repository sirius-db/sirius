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

#include "exchange/fabric.hpp"
#include "op/sirius_physical_operator.hpp"

#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

namespace sirius::exchange {
class exchange_service;
}

namespace sirius::op {

/// How an EXCHANGE_SINK routes rows to workers.
struct exchange_spec {
  enum class mode {
    hash,       ///< By a hash of key_columns.
    range,      ///< By key_columns against range boundaries, set before the first batch. Each
                ///< input batch must be sorted on key_columns, as ORDER_BY leaves it; each
                ///< slice stays sorted.
    broadcast,  ///< Every row to every worker.
    gather,     ///< Every row to worker `target`.
    ghost,      ///< Ghost rows of a window: each other worker gets the rows of this worker that
                ///< its `RANGE BETWEEN preceding PRECEDING AND following FOLLOWING` frames reach,
                ///< and this worker gets none. The input is this worker's range of a distributed
                ///< sort on key_columns, one ascending BIGINT key without NULLs, and the
                ///< boundaries are that sort's. Each slice stays sorted.
  };

  /// Distinct from PARTITION's seed, which partitions each worker's share afterwards.
  static constexpr std::uint32_t default_hash_seed = 0x9e3779b9u;

  mode routing = mode::hash;
  /// hash, range and ghost: the columns routed on.
  std::vector<int> key_columns;
  /// hash: per-key cast before hashing, as PARTITION's; empty = hash as-is.
  std::vector<cudf::data_type> key_cast_types;
  std::uint32_t hash_seed = default_hash_seed;
  /// hash: a row with a NULL in any key column goes to every worker, and so does one row of each
  /// sender's input, so a worker's share is empty only when every worker's is. A MARK join's build
  /// needs both: an unmatched probe row's mark is NULL when the build has a NULL key, or when the
  /// probe key is NULL and the build is not empty, on whichever worker. The extra copy of a keyed
  /// row never matches off its own worker: every probe row with its key hashes to that worker.
  bool null_keys_to_every_worker = false;
  /// range and ghost: the order of each key column.
  std::vector<cudf::order> column_order;
  std::vector<cudf::null_order> null_precedence;
  /// ghost: the frame's offsets, in the key's units; neither is negative.
  std::int64_t preceding = 0;
  std::int64_t following = 0;
  /// gather: the receiving worker.
  exchange::worker_t target = 0;
  /// gather: the target's EXCHANGE_SOURCE is ordered, so this worker's batches must reach it in
  /// their order. A task's output that carries a position (MERGE_SORT's partition) is sent under
  /// that position, since tasks finish, and so send, in any order; output without one is sent in
  /// send order. A sink sees positions on all of its input or on none of it.
  bool ordered = false;
};

/**
 * @brief Sends its pipeline's output to the workers of an exchange: the sending half of an
 * exchange, paired with an EXCHANGE_SOURCE of the same stream on every worker.
 *
 * Each batch is split by the spec and each slice sent to its worker; this worker's own slice is
 * handed over without a copy. When the pipeline finishes, every worker that may receive is told the
 * stream has ended: all workers, or for a gather only the target.
 *
 * In a plan it is the child of its EXCHANGE_SOURCE, so it ends the pipeline of its producer
 * subtree, and that pipeline feeds the source's (dataless) port.
 */
class sirius_physical_exchange_sink : public sirius_physical_operator {
 public:
  static constexpr SiriusPhysicalOperatorType TYPE = SiriusPhysicalOperatorType::EXCHANGE_SINK;

  /// @throws sirius::invalid_input_exception on a spec that does not fit @p types.
  sirius_physical_exchange_sink(duckdb::vector<sirius::logical_type> types,
                                std::size_t estimated_cardinality,
                                std::shared_ptr<exchange::exchange_service> service,
                                exchange::stream_id stream,
                                exchange_spec spec);

  bool is_sink() const override { return true; }

  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }

  [[nodiscard]] exchange_spec const& spec() const noexcept { return _spec; }

  /// range: the world size - 1 boundary rows, over key_columns only, ascending in the spec's
  /// order; worker i gets rows from boundary i - 1 (inclusive) to boundary i (exclusive).
  /// ghost: the same boundaries, which say that worker i owns the keys from boundary i - 1
  /// (inclusive) to boundary i (exclusive). A row's frame spans its key - preceding to its key +
  /// following, so a higher worker i gets the rows with a key of at least boundary i - 1 -
  /// preceding, and a lower worker i those with a key below boundary i + following. The table is
  /// read here, so it must be complete; a NULL boundary, or one that an offset carries past the
  /// limits of BIGINT, is refused.
  void set_range_boundaries(std::shared_ptr<cudf::table const> boundaries);

  /// Splits each batch into its workers' slices, as routed_operator_data. Done here rather than in
  /// sink(): an OOM here reschedules the task, while one in sink() fails the query, since sink()
  /// may already have sent earlier slices.
  std::unique_ptr<operator_data> execute(const operator_data& input_data,
                                         ::cuda::stream_ref stream) override;

  /// Sends each slice to its worker. An ordered gather forwards each batch's optional position
  /// to the transport, which rejects repeated positions or mixed numbering on that stream to
  /// that worker.
  void sink(const operator_data& input_data, ::cuda::stream_ref stream) override;

  /// An empty table shaped like the batches this sink's input produced, or null before the first
  /// one. A producer's batches can carry more columns than its declared types (a partial
  /// aggregate's AVG travels as a sum and a count), so this, not the types, is what an empty batch
  /// of the stream must look like.
  [[nodiscard]] std::unique_ptr<cudf::table> empty_like_input() const;

  [[nodiscard]] std::size_t no_history_peak_memory_estimate(
    const input_stats& stats) const override;

 protected:
  /// Ends the stream to every worker that may receive it.
  void on_finalize_operator() override;

 private:
  /// The slices of @p batch, one per worker; empty for a worker that gets none of it.
  std::vector<std::shared_ptr<cucascade::data_batch>> route(
    cucascade::read_only_data_batch const& batch,
    std::shared_ptr<cucascade::data_batch> const& handle,
    ::cuda::stream_ref stream);

  std::shared_ptr<exchange::exchange_service> _service;
  exchange::stream_id _stream;
  exchange_spec _spec;
  std::mutex _boundaries_mutex;
  /// ghost: boundary i + following below this worker, boundary i - preceding from it on.
  std::shared_ptr<cudf::table const> _boundaries;
  mutable std::mutex _input_schema_mutex;
  /// Empty, with the columns of the first input batch.
  std::unique_ptr<cudf::table> _input_schema;
  /// null_keys_to_every_worker: a row of this worker's input has gone to every worker.
  std::atomic<bool> _every_worker_has_a_row{false};
};

}  // namespace sirius::op
