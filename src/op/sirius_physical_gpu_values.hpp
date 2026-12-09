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

#include "duckdb/common/optionally_owned_ptr.hpp"
#include "duckdb/common/types/column/column_data_collection.hpp"
#include "op/scan/table_scan/scan_contract.hpp"
#include "op/sirius_physical_operator.hpp"

namespace sirius::op::scan::lake {
struct bound_declaration;
}  // namespace sirius::op::scan::lake

#include <atomic>
#include <memory>
#include <utility>

namespace sirius::op {

/**
 * @brief GPU source operator for plan-materialized CPU-side data.
 *
 * Replaces DuckDB source operators whose data already exists at plan time —
 * COLUMN_DATA_SCAN (VALUES clauses, materialized subqueries, statistics
 * propagation results), DUMMY_SCAN (constant-only queries like SELECT 42),
 * and EMPTY_RESULT (WHERE false) — with a first-class pipeline source that
 * is driven by the normal task creator loop and executes as a
 * gpu_pipeline_task. execute() converts the data into a cudf table in the
 * task reservation's GPU memory space.
 *
 * Single-shot: the source's entire content fits one task, so exactly one
 * task input is ever handed out. Unlike GPU_SCAN there is no split
 * connector, scan manager involvement, or ingestible — the data is small
 * and already in memory.
 */
class sirius_physical_gpu_values : public sirius_physical_operator {
 public:
  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::INSERTION_ORDER;
  }

  static constexpr const SiriusPhysicalOperatorType TYPE = SiriusPhysicalOperatorType::GPU_VALUES;

  /// Construct from a COLUMN_DATA_SCAN operator that owns a ColumnDataCollection.
  sirius_physical_gpu_values(duckdb::vector<sirius::logical_type> types,
                             duckdb::idx_t estimated_cardinality,
                             duckdb::optionally_owned_ptr<duckdb::ColumnDataCollection> collection);

  /// Construct for DUMMY_SCAN (produce_single_row = true) or EMPTY_RESULT (false).
  sirius_physical_gpu_values(duckdb::vector<sirius::logical_type> types,
                             duckdb::idx_t estimated_cardinality,
                             bool produce_single_row);

  /// Marks this source as the plan's occurrence of a scan that has no input to read.
  void set_scan_occurrence(
    std::shared_ptr<sirius::transparent::read_view_registry> read_views,
    scan::scan_contract_id contract_id,
    std::shared_ptr<scan::lake::bound_declaration const> declaration = nullptr) noexcept
  {
    _read_views       = std::move(read_views);
    _contract_id      = contract_id;
    _lake_declaration = std::move(declaration);
  }
  /// The declaration this source stands for; null when it is not a declared scan.
  [[nodiscard]] std::shared_ptr<scan::lake::bound_declaration const> const& lake_declaration()
    const noexcept
  {
    return _lake_declaration;
  }
  /// The contract of the scan this source stands for; 0 when it is not a scan.
  [[nodiscard]] scan::scan_contract_id contract_id() const noexcept { return _contract_id; }
  [[nodiscard]] std::shared_ptr<sirius::transparent::read_view_registry> const& read_views()
    const noexcept
  {
    return _read_views;
  }

  // -----------------------------
  // Source interface
  // -----------------------------
  bool is_source() const override { return true; }

  std::optional<task_creation_hint> get_next_task_hint() override;
  [[nodiscard]] bool all_ports_empty() override;
  std::unique_ptr<operator_data> get_next_task_input_data() override;

  // -----------------------------
  // Execution
  // -----------------------------
  /**
   * @brief Materialize the source data as a cudf table on the GPU.
   *
   * COLUMN_DATA_SCAN: converts the ColumnDataCollection chunk-by-chunk into
   * device columns. DUMMY_SCAN: produces a one-row all-null table; when the
   * operator has zero output columns, a one-row all-null TINYINT sentinel
   * column is emitted instead because cudf derives table row count from
   * columns (a 0-column table has 0 rows) — downstream constant projections
   * read num_rows and never the sentinel values. EMPTY_RESULT: produces a
   * 0-row table with the declared schema.
   */
  std::unique_ptr<operator_data> execute(const operator_data& input_data,
                                         ::cuda::stream_ref stream) override;

  [[nodiscard]] std::size_t no_history_peak_memory_estimate(
    const input_stats& stats) const override;

  /// Exact whole-query input basis, known at plan time. This single-shot source yields at most
  /// one ratio sample, so default estimation requires `assume_unit_ratio`.
  [[nodiscard]] std::optional<std::size_t> total_source_input_bytes() const override
  {
    return estimated_source_bytes();
  }

  /**
   * @brief Viability gate: throw for output types the host→device conversion
   *        cannot represent faithfully, triggering DuckDB CPU fallback.
   *
   * Called by the plan generator's replace_with_gpu_values BEFORE the operator
   * is built and before the source's ColumnDataCollection is moved out. UHUGEINT maps to
   * the 8-byte UINT64 (silent value corruption); HUGEINT has a 16-byte DECIMAL128 carrier,
   * but this operator's row copy is not validated for it; sub-int32 decimals and nested
   * types have no cuDF-compatible
   * layout (conversion would fail inside the row-copy loop, failing the
   * query mid-flight instead of falling back).
   */
  static void throw_if_unsupported_types(const duckdb::vector<sirius::logical_type>& types);

  /**
   * @brief Reject a collection that is too large for the single GPU_VALUES task.
   *
   * GPU_VALUES intentionally materializes its source as one cuDF table. The
   * caller must therefore cap the collection before moving it into this
   * operator; oversized collections fall back to DuckDB's streaming CPU path
   * instead of entering an unsplittable GPU OOM retry loop.
   */
  static void throw_if_collection_too_large(const duckdb::ColumnDataCollection& collection,
                                            std::size_t max_source_bytes);

 private:
  [[nodiscard]] std::size_t estimated_source_bytes() const;

  //! The ColumnDataCollection to convert (nullptr for DUMMY_SCAN / EMPTY_RESULT)
  duckdb::optionally_owned_ptr<duckdb::ColumnDataCollection> _collection;
  //! Whether to produce a single all-null row (DUMMY_SCAN behavior)
  bool _produce_single_row{false};
  std::shared_ptr<sirius::transparent::read_view_registry> _read_views;
  scan::scan_contract_id _contract_id = 0;
  std::shared_ptr<scan::lake::bound_declaration const> _lake_declaration;
  //! Latched by the first successful get_next_task_hint. The source is
  //! single-shot: one task converts everything, so concurrent scheduling
  //! requests from the task creator must not both see READY.
  std::atomic<bool> _task_scheduled{false};
  //! Set once get_next_task_input_data hands out the single task input;
  //! drives all_ports_empty so the task creation loop makes exactly one task.
  std::atomic<bool> _input_handed_out{false};
};

}  // namespace sirius::op
