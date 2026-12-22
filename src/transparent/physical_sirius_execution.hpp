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

#include "op/scan/table_scan/bound_read_view.hpp"
#include "op/sirius_physical_operator.hpp"
#include "planner/delim_cte_proof.hpp"
#include "transparent/plan_source_policy.hpp"
#include "transparent/read_view_registry.hpp"

#include <duckdb/common/enums/physical_operator_type.hpp>
#include <duckdb/execution/physical_operator.hpp>
#include <duckdb/planner/logical_operator.hpp>

#include <cstdint>
#include <memory>

namespace duckdb {
class PreparedStatementData;
class SiriusContext;
}  // namespace duckdb

namespace sirius::transparent {

/// \brief A DuckDB PhysicalOperator that transparently wraps Sirius GPU execution.
///
/// This operator replaces DuckDB's normal physical plan when transparent GPU execution is
/// enabled. It acts as a source operator: DuckDB's executor calls GetData() to retrieve
/// results, which are produced by executing the Sirius physical plan on the GPU.
///
/// Created by SiriusContext::OnFinalizePrepare when the query is GPU-acceleratable.
class PhysicalSiriusExecution : public duckdb::PhysicalOperator {
 public:
  static constexpr const duckdb::PhysicalOperatorType TYPE =
    duckdb::PhysicalOperatorType::EXTENSION;

  PhysicalSiriusExecution(
    duckdb::PhysicalPlan& physical_plan,
    duckdb::unique_ptr<duckdb::LogicalOperator> logical_plan,
    candidate_origin logical_plan_origin,
    std::optional<sirius::op::scan::logical_bound_read_view_capture> logical_original_views,
    std::vector<sirius::op::scan::bound_read_view> physical_original_views,
    std::string query_sql,
    duckdb::vector<duckdb::LogicalType> types,
    duckdb::vector<duckdb::Identifier> names,
    duckdb::shared_ptr<duckdb::PreparedStatementData> cpu_fallback_prepared,
    plan_source_policy source_policy,
    duckdb::idx_t estimated_cardinality,
    duckdb::unique_ptr<sirius::op::sirius_physical_operator> validated_sirius_plan = nullptr,
    std::uint64_t validated_plan_pin_epoch                                         = 0,
    std::optional<uint64_t> captured_transaction_id                                = std::nullopt,
    std::shared_ptr<sirius::planner::delim_cte_proofs const> cte_reader_proofs     = nullptr,
    std::uint64_t validated_distributed_query                                      = 0,
    bool plan_rewritten                                                            = false);

  // Source operator interface
  bool IsSource() const override { return true; }
  duckdb::unique_ptr<duckdb::GlobalSourceState> GetGlobalSourceState(
    duckdb::ClientContext& context) const override;
  duckdb::unique_ptr<duckdb::LocalSourceState> GetLocalSourceState(
    duckdb::ExecutionContext& context, duckdb::GlobalSourceState& gstate) const override;
  duckdb::SourceResultType GetDataInternal(duckdb::ExecutionContext& context,
                                           duckdb::DataChunk& chunk,
                                           duckdb::OperatorSourceInput& input) const override;

  std::string GetName() const override { return "SIRIUS_GPU_EXECUTION"; }

 private:
  friend class duckdb::SiriusContext;
  /// A reusable copy of the optimized logical plan.
  /// DuckDB can execute the same prepared physical operator multiple times, so
  /// we rebuild a fresh Sirius physical plan from this template for each run.
  /// May be null when the plan contains a non-Copy()-able LogicalGet (a table
  /// function whose bind_data has no serializer) — in that case we fall back to
  /// re-planning from `unbound_statement_`.
  /// Mutable: GetDataInternal is `const` per the DuckDB interface, but on the
  /// first execute we may discover Copy() throws and need to clear this so
  /// future executes skip straight to the replan path.
  mutable duckdb::unique_ptr<duckdb::LogicalOperator> logical_plan_;

  /// Copying a SQL-replanned template cannot restore hook-original correspondence.
  candidate_origin logical_plan_origin_;

  /// Delim-CTE reader proofs captured with `logical_plan_`; they hold for its copies too, and for
  /// nothing replanned from SQL. Null when the capture had none.
  std::shared_ptr<sirius::planner::delim_cte_proofs const> cte_reader_proofs_;

  /// Optimizer-hook originals, generation-stamped and keyed by LogicalGet table index.
  /// Execution rebuilds compare candidates against this retained capture.
  mutable std::optional<sirius::op::scan::logical_bound_read_view_capture> logical_original_views_;

  /// Bound views captured from DuckDB's retained CPU plan at finalize.
  mutable std::vector<sirius::op::scan::bound_read_view> physical_original_views_;

  /// Original SQL string used to re-plan when `logical_plan_` cannot be
  /// copied (e.g. queries against table functions whose bind_data does not
  /// implement serialization). Captured up-front because
  /// PreparedStatementData::unbound_statement is not yet populated when
  /// OnFinalizePrepare runs.
  std::string query_sql_;

  /// Output column names (needed for result construction).
  duckdb::vector<duckdb::Identifier> result_names_;

  /// DuckDB's CPU physical plan, wrapped in a minimal PreparedStatementData and
  /// stashed at OnFinalizePrepare before this operator replaced it. On a GPU
  /// execution failure, GetDataInternal runs it on a private duckdb::Executor bound
  /// to the same ClientContext (same transaction/MVCC snapshot). shared_ptr so the
  /// const source state can keep it alive across the nested run.
  duckdb::shared_ptr<duckdb::PreparedStatementData> cpu_fallback_prepared_;

  /// Whether the pre-optimize hook rewrote the logical plan `cpu_fallback_prepared_` was built
  /// from. A runtime fallback then plans `query_sql_` again, without the rewrites, and runs that.
  /// It keeps the stashed plan when the statement cannot be planned from its text alone: an
  /// EXECUTE of a prepared statement, or a statement with parameters.
  bool plan_rewritten_ = false;

  /// Derived from the retained CPU plan before any SQL replan.
  plan_source_policy source_policy_;
  std::optional<uint64_t> captured_transaction_id_;

  /// The plan OnFinalizePrepare built while validating GPU support. The first GetData consumes
  /// it rather than rebuilding an identical one. Mutable: consumed from a `const` GetData.
  mutable duckdb::unique_ptr<sirius::op::sirius_physical_operator> validated_sirius_plan_;

  /// Pinned-registry epoch observed while building validated_sirius_plan_. The plan bakes in
  /// pin-derived decisions, and pin/unpin can land between that window and this operator's
  /// execution window, so the plan is reused only while the epoch still matches.
  std::uint64_t validated_plan_pin_epoch_ = 0;

  /// The distributed query validated_sirius_plan_ runs, 0 if none. The window that reuses the
  /// plan adopts it, so a failure aborts it on the peers and retirement waits for its sends.
  std::uint64_t validated_distributed_query_ = 0;
};

}  // namespace sirius::transparent
