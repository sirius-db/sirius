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

#include "transparent/gpu_plan_validation.hpp"

#include "log/logging.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "transparent/physical_sirius_execution.hpp"
#include "transparent/sirius_optimizer_extension.hpp"

#include <duckdb/common/assert.hpp>
#include <duckdb/common/exception.hpp>
#include <duckdb/common/types/value.hpp>
#include <duckdb/execution/physical_plan_generator.hpp>
#include <duckdb/main/client_context.hpp>
#include <duckdb/main/prepared_statement_data.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/sql_statement.hpp>
#include <duckdb/planner/planner.hpp>

#include <utility>

namespace sirius::transparent {

planning_candidate::planning_candidate(
  duckdb::unique_ptr<duckdb::LogicalOperator> plan,
  candidate_origin origin,
  std::shared_ptr<planner::delim_cte_proofs const> cte_reader_proofs) noexcept
  : plan_(std::move(plan)), origin_(origin), cte_reader_proofs_(std::move(cte_reader_proofs))
{
}

planning_candidate planning_candidate::captured(
  duckdb::unique_ptr<duckdb::LogicalOperator> plan,
  std::shared_ptr<planner::delim_cte_proofs const> cte_reader_proofs)
{
  if (!plan) { throw duckdb::InternalException("planning_candidate::captured: null plan"); }
  return planning_candidate(std::move(plan), candidate_origin::copy, std::move(cte_reader_proofs));
}

std::optional<planning_candidate> planning_candidate::replan(
  duckdb::unique_ptr<duckdb::SQLStatement> statement, duckdb::ClientContext& context)
{
  duckdb::SiriusContext::InternalQueryGuard guard(context);  // suppress recursive optimizer hooks
  duckdb::Planner planner(context);
  planner.CreatePlan(std::move(statement));
  // An unresolved parameter can leave no plan.
  if (!planner.plan) { throw duckdb::InternalException("replan produced no logical plan"); }
  duckdb::Optimizer optimizer(*planner.binder, context);
  auto plan = optimizer.Optimize(std::move(planner.plan));
  if (!plan) { return std::nullopt; }
  // The proofs describe the captured plan only; a plan replanned from SQL gets none.
  return planning_candidate(std::move(plan), candidate_origin::replan, nullptr);
}

std::optional<planning_candidate> planning_candidate::copy_of(
  duckdb::LogicalOperator const& plan,
  duckdb::ClientContext& context,
  std::shared_ptr<planner::delim_cte_proofs const> cte_reader_proofs)
{
  try {
    return planning_candidate(
      copy_logical_plan(plan, context), candidate_origin::copy, std::move(cte_reader_proofs));
  } catch (duckdb::NotImplementedException&) {
    // A LogicalGet whose bind_data has no serializer does not implement Copy.
    return std::nullopt;
  }
}

std::optional<planning_candidate> planning_candidate::copy_of(planning_candidate const& source,
                                                              duckdb::ClientContext& context)
{
  if (!source.plan_) {
    throw duckdb::InternalException("planning_candidate::copy_of: the plan was released");
  }
  auto copy = copy_of(*source.plan_, context, source.cte_reader_proofs_);
  if (copy) { copy->origin_ = source.origin_; }
  return copy;
}

cpu_replay_plan::cpu_replay_plan(duckdb::shared_ptr<duckdb::PreparedStatementData> prepared)
  : prepared_(std::move(prepared))
{
  if (!prepared_ || !prepared_->physical_plan) {
    throw duckdb::InternalException("cpu_replay_plan: no CPU physical plan");
  }
}

validated::validated(duckdb::unique_ptr<op::sirius_physical_operator> plan,
                     std::optional<op::scan::logical_bound_read_view_capture> logical_views,
                     std::vector<op::scan::bound_read_view> physical_views,
                     std::uint64_t pin_epoch,
                     candidate_origin origin,
                     std::shared_ptr<planner::delim_cte_proofs const> cte_reader_proofs,
                     std::uint64_t distributed_query) noexcept
  : plan_(std::move(plan)),
    logical_views_(std::move(logical_views)),
    physical_views_(std::move(physical_views)),
    pin_epoch_(pin_epoch),
    origin_(origin),
    cte_reader_proofs_(std::move(cte_reader_proofs)),
    distributed_query_(distributed_query)
{
}

op::sirius_physical_operator const& validated::plan() const
{
  if (!plan_) { throw duckdb::InternalException("validated: the plan was installed"); }
  return *plan_;
}

std::variant<validated, read_view_mismatch> const& gpu_plan_validation::result() const&
{
  if (installed_) {
    throw duckdb::InternalException("gpu_plan_validation: the plan was installed");
  }
  return result_;
}

validated& gpu_plan_validation::take_validated()
{
  auto* plan = std::get_if<validated>(&result_);
  if (!plan || installed_) {
    throw duckdb::InternalException("gpu_plan_validation: no validated plan to install");
  }
  installed_ = true;
  return *plan;
}

template <class Arena>
PhysicalSiriusExecution& gpu_plan_validation::install(Arena& arena, execution_inputs inputs) &&
{
  auto& plan        = take_validated();
  auto* replay      = std::get_if<cpu_replay_plan>(&inputs.cpu_replay);
  auto cpu_fallback = replay ? std::move(*replay).into_prepared()
                             : duckdb::shared_ptr<duckdb::PreparedStatementData>{};
  auto& sirius_op   = arena.template Make<PhysicalSiriusExecution>(std::move(inputs.template_plan),
                                                                 plan.origin_,
                                                                 std::move(plan.logical_views_),
                                                                 std::move(plan.physical_views_),
                                                                 std::move(inputs.query_sql),
                                                                 std::move(inputs.types),
                                                                 std::move(inputs.names),
                                                                 std::move(cpu_fallback),
                                                                 std::move(inputs.source_policy),
                                                                 inputs.estimated_cardinality,
                                                                 std::move(plan.plan_),
                                                                 plan.pin_epoch_,
                                                                 inputs.transaction_id,
                                                                 std::move(plan.cte_reader_proofs_),
                                                                 plan.distributed_query_,
                                                                 inputs.plan_rewritten);
  return static_cast<PhysicalSiriusExecution&>(sirius_op);
}

template PhysicalSiriusExecution& gpu_plan_validation::install(duckdb::PhysicalPlan&,
                                                               execution_inputs) &&;
template PhysicalSiriusExecution& gpu_plan_validation::install(duckdb::PhysicalPlanGenerator&,
                                                               execution_inputs) &&;

gpu_plan_validation gpu_plan_validation::run(
  duckdb::SiriusContext& sirius_context,
  duckdb::ClientContext& context,
  planning_candidate candidate,
  std::optional<op::scan::logical_bound_read_view_capture> logical_views,
  duckdb::PhysicalOperator const* cpu_root,
  std::string const& copy_statement_sql,
  duckdb::SiriusConnectionState* connection)
{
  if (!candidate.plan_) {
    throw duckdb::InternalException("gpu_plan_validation: the candidate's plan was released");
  }
  return gpu_plan_validation(sirius_context,
                             context,
                             std::move(candidate),
                             std::move(logical_views),
                             cpu_root,
                             copy_statement_sql,
                             connection);
}

gpu_plan_validation::gpu_plan_validation(
  duckdb::SiriusContext& sirius_context,
  duckdb::ClientContext& context,
  planning_candidate candidate,
  std::optional<op::scan::logical_bound_read_view_capture> logical_views,
  duckdb::PhysicalOperator const* cpu_root,
  std::string const& copy_statement_sql,
  duckdb::SiriusConnectionState* connection)
  // Protect pin-registry reads and GPU plan validation against maintenance.
  : permit_(sirius_context, context, sirius::exec::query_admission::access::planning),
    result_(validate(sirius_context,
                     context,
                     std::move(candidate),
                     std::move(logical_views),
                     cpu_root,
                     copy_statement_sql,
                     connection))
{
}

std::variant<validated, read_view_mismatch> gpu_plan_validation::validate(
  duckdb::SiriusContext& sirius_context,
  duckdb::ClientContext& context,
  planning_candidate candidate,
  std::optional<op::scan::logical_bound_read_view_capture> logical_views,
  duckdb::PhysicalOperator const* cpu_root,
  std::string const& copy_statement_sql,
  duckdb::SiriusConnectionState* connection)
{
  using generator = sirius::planner::sirius_physical_plan_generator;

  auto physical_original_views = cpu_root
                                   ? sirius::op::scan::capture_bound_read_views(*cpu_root, context)
                                   : std::vector<sirius::op::scan::bound_read_view>{};

  auto planner = connection
                   ? std::make_unique<generator>(context,
                                                 sirius::planner::scan_contract_provenance{
                                                   std::nullopt, connection->planning_generation()})
                   : std::make_unique<generator>(context);

  planner->cte_reader_proofs  = candidate.cte_reader_proofs_;
  planner->copy_statement_sql = copy_statement_sql;
  // Stamp the pinned-registry epoch the plan was built against: the execution window re-checks
  // it and rebuilds if a pin or unpin landed in between.
  auto const pin_epoch = sirius_context.get_scan_manager().pin_registry_epoch();
  auto sirius_plan     = planner->create_plan(std::move(candidate.plan_));
  // The plan's distributed query number, if it has one: a later statement that reuses the plan
  // (EXECUTE of a prepared statement) ties it to its own execution window.
  auto const distributed_query = connection ? connection->planned_distributed_query : 0;

  duckdb::Value read_view_injection;
  if (context.TryGetCurrentSetting("sirius_test_inject_read_view_mismatch", read_view_injection) &&
      !read_view_injection.IsNull()) {
    auto const stage = read_view_injection.ToString();
    if (stage == "finalize" || stage == "swap") {
      planner->read_views->inject_mismatch_for_testing(stage == "swap");
    }
  }

  auto comparison = compare_read_views(candidate.origin_,
                                       logical_views ? &*logical_views : nullptr,
                                       physical_original_views,
                                       *planner->read_views);
  if (!comparison.equal) {
    auto message = describe_read_view_mismatch(comparison);
    SIRIUS_LOG_INFO("Transparent execution read-view comparison failed ({}): {}",
                    candidate.origin_ == candidate_origin::copy ? "copy" : "replan",
                    message);
    return read_view_mismatch{std::move(message)};
  }
  share_equal_read_view_identities(
    logical_views ? &*logical_views : nullptr, physical_original_views, *planner->read_views);
  planner->read_views->publish_correspondence(
    sirius::op::scan::certificate_evidence_scope::binding_correspondence,
    comparison.correspondence,
    physical_original_views);

  SIRIUS_LOG_INFO("Transparent execution: Sirius physical plan generated successfully");

  return validated(std::move(sirius_plan),
                   std::move(logical_views),
                   std::move(physical_original_views),
                   pin_epoch,
                   candidate.origin_,
                   candidate.cte_reader_proofs_,
                   distributed_query);
}

}  // namespace sirius::transparent
