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

#include "exec/batch_stream.hpp"
#include "op/scan/table_scan/scan_contract.hpp"
#include "op/sirius_physical_operator.hpp"

#include <cucascade/data/data_repository.hpp>

#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <set>

namespace sirius::op {

/// Plan leaf over a batch_stream. Repository IS the queue; sender-set EOS; task-protocol glue.
class sirius_physical_streaming_source : public sirius_physical_operator {
 public:
  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }

  static constexpr SiriusPhysicalOperatorType TYPE = SiriusPhysicalOperatorType::STREAMING_SOURCE;

  /// @param input_repository The queue this source drains. Must not be null.
  /// @param expected_senders Senders that must `close_input` before EOS.
  /// @throws sirius::invalid_input_exception when `input_repository` is null.
  sirius_physical_streaming_source(
    duckdb::vector<sirius::logical_type> types,
    std::size_t estimated_cardinality,
    std::shared_ptr<cucascade::shared_data_repository> input_repository,
    std::set<exec::sender_id_t> expected_senders,
    std::shared_ptr<sirius::transparent::read_view_registry> read_views = nullptr,
    scan::scan_contract_id contract_id                                  = 0);

  /// The row count the fragment declared for this stream, summed over its senders
  /// (`exec::stream_input_binding::estimated_rows`), or nullopt when it declared none. Set once
  /// by the plan generator and read by GPU admission (planner/gpu_admission.hpp), which sizes
  /// the stream from it only while the stream is still open (see closed_input_bytes).
  /// `estimated_cardinality` cannot stand in: DuckDB plans an undeclared stream as one row, so
  /// it does not say whether a count was declared.
  void set_declared_rows(std::optional<std::uint64_t> rows) noexcept { _declared_rows = rows; }
  [[nodiscard]] std::optional<std::uint64_t> declared_rows() const noexcept
  {
    return _declared_rows;
  }

  /// The decoded bytes of the batches queued on this stream, once no more can arrive: every
  /// expected sender has closed it, or an error ended it. nullopt while a sender is still open.
  /// Each batch reports its own size (`get_uncompressed_data_size_in_bytes()`), in whichever
  /// memory tier it is, so this is the stream's real size and not an estimate. Saturates.
  ///
  /// GPU admission sizes a closed stream from this. A fragment's streams are all closed by
  /// then: `exec::streaming_fragment::run()` refuses to start while an input is open. Reads
  /// the queue without popping it; takes a read lock on each batch in turn, which waits while
  /// another thread holds that batch exclusively (a spill to another tier).
  [[nodiscard]] std::optional<std::uint64_t> closed_input_bytes() const;

  [[nodiscard]] scan::bound_table_scan const& scan_contract() const;
  [[nodiscard]] scan::scan_contract_id contract_id() const noexcept { return _contract_id; }
  [[nodiscard]] std::shared_ptr<sirius::transparent::read_view_registry> const& read_views()
    const noexcept
  {
    return _read_views;
  }

  /// Wire EOS → update_pipeline_status(false); on_data → schedule(head) (self-nomination).
  /// Without on_data, a WAITING source stays dropped until a task completes — which never happens.
  void set_pipeline(std::shared_ptr<pipeline::sirius_pipeline> pipeline) override;

  // -----------------------------------------------------------------------
  // Producer side — session / wrapper, any thread
  // -----------------------------------------------------------------------

  /// @return false if terminal (S1). Ignoring the return silently drops the batch.
  [[nodiscard]] bool push(std::shared_ptr<cucascade::data_batch> batch);

  /// Sender-set EOS: idempotent per sender.
  /// @throws sirius::invalid_input_exception when `sender` is not expected.
  void close_input(exec::sender_id_t sender);

  /// Poison the input stream (S2 / P1–P4); rethrown from get_next_task_input_data(), never a
  /// clean EOS.
  /// @throws sirius::invalid_input_exception when `error` is null.
  void fail_input(std::exception_ptr error);

  [[nodiscard]] exec::batch_stream& stream() { return *_input; }

  // -----------------------------------------------------------------------
  // Source interface
  // -----------------------------------------------------------------------

  bool is_source() const override { return true; }

  /// READY on HAS_DATA (incl. pending error / P4); WAITING_FOR_INPUT_DATA{nullptr} while
  /// open+empty; nullopt only at clean EOS.
  [[nodiscard]] std::optional<task_creation_hint> get_next_task_hint() override;

  /// Clean EOS only (S3). Drives task-creation and port-less pipeline-finish.
  [[nodiscard]] bool all_ports_empty() override;

  /// Pop one batch. @throws pending producer error before anything queued (S4).
  std::unique_ptr<operator_data> get_next_task_input_data() override;

  // -----------------------------------------------------------------------
  // Execution
  // -----------------------------------------------------------------------

  /// Pass-through: batches are already materialized.
  std::unique_ptr<operator_data> execute(const operator_data& input,
                                         ::cuda::stream_ref stream) override;

  /// Pass-through: return input bytes so the default 2× heuristic does not over-reserve.
  [[nodiscard]] std::size_t no_history_peak_memory_estimate(
    const input_stats& stats) const override;

 private:
  /// Shared so producer threads co-own the stream past this operator.
  std::shared_ptr<exec::batch_stream> _input;
  std::shared_ptr<sirius::transparent::read_view_registry> _read_views;
  scan::scan_contract_id _contract_id = 0;
  std::optional<std::uint64_t> _declared_rows;
};

}  // namespace sirius::op
