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

#include "op/scan/table_scan/bound_read_view.hpp"
#include "op/sirius_physical_operator.hpp"
#include "planner/delim_cte_proof.hpp"
#include "sirius_context.hpp"
#include "transparent/plan_source_policy.hpp"
#include "transparent/read_view_registry.hpp"

#include <duckdb/planner/logical_operator.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace duckdb {
class PhysicalOperator;
class PhysicalPlan;
class PhysicalPlanGenerator;
class PreparedStatementData;
class SQLStatement;
}  // namespace duckdb

namespace sirius::transparent {

class PhysicalSiriusExecution;

/// \brief An optimized logical plan ready for GPU validation, and where it came from.
///
/// Every candidate is complete before validation takes the planning permit: copying can rebind
/// table functions and replanning binds the statement, and either may wait on maintenance.
class planning_candidate {
 public:
  /// The optimizer hook's capture of the plan DuckDB is running. @p cte_reader_proofs describe
  /// that plan, and hold for its copies. Throws duckdb::InternalException when @p plan is null.
  [[nodiscard]] static planning_candidate captured(
    duckdb::unique_ptr<duckdb::LogicalOperator> plan,
    std::shared_ptr<planner::delim_cte_proofs const> cte_reader_proofs);

  /// Plans @p statement again with the optimizer hooks suppressed. Empty when the optimizer
  /// returns no plan. Throws duckdb::InternalException when the planner makes none.
  [[nodiscard]] static std::optional<planning_candidate> replan(
    duckdb::unique_ptr<duckdb::SQLStatement> statement, duckdb::ClientContext& context);

  /// Copies @p plan, which the caller keeps. Empty when the plan holds bind data that cannot be
  /// copied; plan the statement again instead.
  [[nodiscard]] static std::optional<planning_candidate> copy_of(
    duckdb::LogicalOperator const& plan,
    duckdb::ClientContext& context,
    std::shared_ptr<planner::delim_cte_proofs const> cte_reader_proofs = nullptr);

  /// Copies @p source, keeping its origin and proofs. Empty when the plan holds bind data that
  /// cannot be copied; validate @p source itself instead. Throws duckdb::InternalException when
  /// @p source has released its plan.
  [[nodiscard]] static std::optional<planning_candidate> copy_of(planning_candidate const& source,
                                                                 duckdb::ClientContext& context);

  [[nodiscard]] candidate_origin origin() const noexcept { return origin_; }
  [[nodiscard]] std::shared_ptr<planner::delim_cte_proofs const> const& cte_reader_proofs()
    const noexcept
  {
    return cte_reader_proofs_;
  }

  /// Releases the logical plan, for PhysicalSiriusExecution to rebuild from.
  [[nodiscard]] duckdb::unique_ptr<duckdb::LogicalOperator> into_plan() && noexcept
  {
    return std::move(plan_);
  }

 private:
  friend class gpu_plan_validation;

  planning_candidate(duckdb::unique_ptr<duckdb::LogicalOperator> plan,
                     candidate_origin origin,
                     std::shared_ptr<planner::delim_cte_proofs const> cte_reader_proofs) noexcept;

  duckdb::unique_ptr<duckdb::LogicalOperator> plan_;
  candidate_origin origin_;
  std::shared_ptr<planner::delim_cte_proofs const> cte_reader_proofs_;
};

/// \brief DuckDB's CPU plan, run on a runtime GPU failure.
class cpu_replay_plan {
 public:
  /// Throws duckdb::InternalException when @p prepared holds no physical plan.
  explicit cpu_replay_plan(duckdb::shared_ptr<duckdb::PreparedStatementData> prepared);

  [[nodiscard]] duckdb::shared_ptr<duckdb::PreparedStatementData> into_prepared() && noexcept
  {
    return std::move(prepared_);
  }

 private:
  duckdb::shared_ptr<duckdb::PreparedStatementData> prepared_;
};

/// \brief The statement must not replay on the CPU: a runtime GPU failure surfaces as an error.
struct no_cpu_replay {};

/// \brief Statement state that PhysicalSiriusExecution keeps beside the validated plan.
struct execution_inputs {
  /// The logical plan to rebuild from on later executions. Null when the plan cannot be copied,
  /// and PhysicalSiriusExecution replans `query_sql` instead.
  duckdb::unique_ptr<duckdb::LogicalOperator> template_plan;
  std::string query_sql;
  duckdb::vector<duckdb::LogicalType> types;
  duckdb::vector<duckdb::Identifier> names;
  std::variant<cpu_replay_plan, no_cpu_replay> cpu_replay;
  plan_source_policy source_policy;
  duckdb::idx_t estimated_cardinality = 0;
  std::optional<uint64_t> transaction_id;
  bool plan_rewritten = false;
};

/// \brief A Sirius plan proven to read what DuckDB's plan reads. Only gpu_plan_validation makes
/// one, and only it installs one.
class validated {
 public:
  /// Throws duckdb::InternalException once the plan is installed.
  [[nodiscard]] op::sirius_physical_operator const& plan() const;
  /// Identity-shared with the candidate's read views.
  [[nodiscard]] std::optional<op::scan::logical_bound_read_view_capture> const& logical_views()
    const noexcept
  {
    return logical_views_;
  }
  [[nodiscard]] std::vector<op::scan::bound_read_view> const& physical_views() const noexcept
  {
    return physical_views_;
  }
  /// Pinned-registry epoch the plan was built against.
  [[nodiscard]] std::uint64_t pin_epoch() const noexcept { return pin_epoch_; }
  [[nodiscard]] candidate_origin origin() const noexcept { return origin_; }
  [[nodiscard]] std::shared_ptr<planner::delim_cte_proofs const> const& cte_reader_proofs()
    const noexcept
  {
    return cte_reader_proofs_;
  }
  /// The plan's distributed query, 0 if none.
  [[nodiscard]] std::uint64_t distributed_query() const noexcept { return distributed_query_; }

 private:
  friend class gpu_plan_validation;

  validated(duckdb::unique_ptr<op::sirius_physical_operator> plan,
            std::optional<op::scan::logical_bound_read_view_capture> logical_views,
            std::vector<op::scan::bound_read_view> physical_views,
            std::uint64_t pin_epoch,
            candidate_origin origin,
            std::shared_ptr<planner::delim_cte_proofs const> cte_reader_proofs,
            std::uint64_t distributed_query) noexcept;

  duckdb::unique_ptr<op::sirius_physical_operator> plan_;
  std::optional<op::scan::logical_bound_read_view_capture> logical_views_;
  std::vector<op::scan::bound_read_view> physical_views_;
  std::uint64_t pin_epoch_;
  candidate_origin origin_;
  std::shared_ptr<planner::delim_cte_proofs const> cte_reader_proofs_;
  std::uint64_t distributed_query_;
};

/// \brief The candidate's Sirius plan reads something other than DuckDB's plan.
struct read_view_mismatch {
  std::string message;
};

/// \brief Builds a Sirius plan for a candidate and compares its read views with DuckDB's plan.
///
/// Holds a planning permit from before the build until it is destroyed, so the caller can
/// install the plan under the same permit. Logs a read-view mismatch but records no transparent
/// fallback or mismatch counters; a plan the generator declines propagates as its exception.
class gpu_plan_validation {
 public:
  /// Planning has side effects: it records scan certification verdicts and semantic declines and,
  /// on a distributed @p connection, claims the process's distributed connection, advances its
  /// query sequence and sets its planned_distributed_query. @p cpu_root is DuckDB's physical plan,
  /// if any. @p connection, if any, also stamps the scan contracts with its planning generation.
  /// @p copy_statement_sql only feeds the generator's COPY statement planning. Throws
  /// duckdb::InternalException when @p candidate has released its plan.
  [[nodiscard]] static gpu_plan_validation run(
    duckdb::SiriusContext& sirius_context,
    duckdb::ClientContext& context,
    planning_candidate candidate,
    std::optional<op::scan::logical_bound_read_view_capture> logical_views,
    duckdb::PhysicalOperator const* cpu_root,
    std::string const& copy_statement_sql,
    duckdb::SiriusConnectionState* connection);

  gpu_plan_validation(gpu_plan_validation const&)            = delete;
  gpu_plan_validation& operator=(gpu_plan_validation const&) = delete;

  /// Throws duckdb::InternalException once the plan is installed.
  [[nodiscard]] std::variant<validated, read_view_mismatch> const& result() const&;
  std::variant<validated, read_view_mismatch> const& result() const&& = delete;

  /// Makes the PhysicalSiriusExecution that runs the validated plan in @p arena, a
  /// duckdb::PhysicalPlan or duckdb::PhysicalPlanGenerator. The only construction site of
  /// PhysicalSiriusExecution. Throws InternalException unless result() holds a validated plan
  /// that is not yet installed. With no_cpu_replay, a runtime GPU failure surfaces as an error.
  template <class Arena>
  PhysicalSiriusExecution& install(Arena& arena, execution_inputs inputs) &&;

 private:
  gpu_plan_validation(duckdb::SiriusContext& sirius_context,
                      duckdb::ClientContext& context,
                      planning_candidate candidate,
                      std::optional<op::scan::logical_bound_read_view_capture> logical_views,
                      duckdb::PhysicalOperator const* cpu_root,
                      std::string const& copy_statement_sql,
                      duckdb::SiriusConnectionState* connection);

  static std::variant<validated, read_view_mismatch> validate(
    duckdb::SiriusContext& sirius_context,
    duckdb::ClientContext& context,
    planning_candidate candidate,
    std::optional<op::scan::logical_bound_read_view_capture> logical_views,
    duckdb::PhysicalOperator const* cpu_root,
    std::string const& copy_statement_sql,
    duckdb::SiriusConnectionState* connection);

  /// The validated plan, marked installed.
  validated& take_validated();

  // Declared first: the permit is taken before validation and released after the result.
  duckdb::SiriusContext::SlotGuard permit_;
  std::variant<validated, read_view_mismatch> result_;
  bool installed_ = false;
};

}  // namespace sirius::transparent
