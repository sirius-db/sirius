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
#include "sirius_context.hpp"

#include <duckdb/common/exception.hpp>
#include <duckdb/common/types/value.hpp>
#include <duckdb/execution/physical_plan_generator.hpp>
#include <duckdb/main/client_context.hpp>
#include <duckdb/main/prepared_statement_data.hpp>
#include <duckdb/planner/logical_operator.hpp>

#include <optional>
#include <utility>

namespace sirius::transparent {

validated_gpu_plan validate_gpu_plan(
  duckdb::SiriusContext& sirius_context,
  duckdb::ClientContext& context,
  duckdb::PreparedStatementData const& prepared,
  duckdb::unique_ptr<duckdb::LogicalOperator>&& validation_plan,
  candidate_origin origin,
  op::scan::logical_bound_read_view_capture* logical_original_views,
  std::shared_ptr<planner::delim_cte_proofs const> const& cte_reader_proofs,
  std::string const& current_query_sql,
  duckdb::SiriusConnectionState* conn_state)
{
  auto physical_original_views = prepared.physical_plan ? op::scan::capture_bound_read_views(
                                                            prepared.physical_plan->Root(), context)
                                                        : std::vector<op::scan::bound_read_view>{};
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
  // create_plan prepares the SDK scans. Check each original occurrence before
  // it can open a file, then check the lowered contracts again below.
  if (conn_state && conn_state->has_paimon_inputs()) {
    auto const count = conn_state->paimon_request()->inputs.size();
    auto copies      = op::scan::capture_bound_read_views(*validation_plan, context);
    if (origin != candidate_origin::copy || !logical_original_views ||
        logical_original_views->views.size() != count || physical_original_views.size() != count ||
        copies.size() != count)
      throw duckdb::InvalidInputException("Incomplete Paimon binding correspondence");
    std::vector<original_binding> originals;
    std::vector<candidate_binding> candidates;
    std::vector<op::scan::read_view_fingerprint> fingerprints;
    for (auto const& binding : logical_original_views->views)
      originals.push_back(
        {binding.table_index, std::make_shared<op::scan::bound_read_view const>(binding.view)});
    for (auto& binding : copies)
      candidates.push_back({binding.table_index,
                            std::make_shared<op::scan::bound_read_view const>(
                              std::move(binding.view))});
    for (auto const& view : physical_original_views) {
      if (!view.identity) throw duckdb::InvalidInputException("Missing original Paimon identity");
      fingerprints.push_back(view.identity->fingerprint);
    }
    auto check = compare_read_views(origin, originals, fingerprints, candidates);
    if (!check.equal) {
      sirius_context.record_transparent_read_view_mismatch();
      throw duckdb::InvalidInputException(describe_read_view_mismatch(check));
    }
  }
#endif
  auto planner =
    conn_state
      ? std::make_unique<planner::sirius_physical_plan_generator>(
          context,
          planner::scan_contract_provenance{std::nullopt, conn_state->planning_generation()})
      : std::make_unique<planner::sirius_physical_plan_generator>(context);

  planner->cte_reader_proofs  = cte_reader_proofs;
  planner->copy_statement_sql = current_query_sql;
  // Hand the validated plan over instead of discarding it, so the first execution can skip
  // an identical rebuild. Stamp the pinned-registry epoch the plan was built against: the
  // execution window re-checks it and rebuilds if a pin or unpin landed in between.
  auto const pin_epoch = sirius_context.get_scan_manager().pin_registry_epoch();
  auto plan            = planner->create_plan(std::move(validation_plan));
  // The plan's distributed query number, if it has one: a later statement that reuses the plan
  // (EXECUTE of a prepared statement) ties it to its own execution window.
  auto const distributed_query = conn_state ? conn_state->planned_distributed_query : 0;

  duckdb::Value read_view_injection;
  if (context.TryGetCurrentSetting("sirius_test_inject_read_view_mismatch", read_view_injection) &&
      !read_view_injection.IsNull()) {
    auto const stage = read_view_injection.ToString();
    if (stage == "finalize" || stage == "swap") {
      planner->read_views->inject_mismatch_for_testing(stage == "swap");
    }
  }

  auto comparison = compare_read_views(
    origin, logical_original_views, physical_original_views, *planner->read_views);
  if (!comparison.equal) {
    auto message = describe_read_view_mismatch(comparison);
    sirius_context.record_transparent_read_view_mismatch();
    SIRIUS_LOG_INFO("Transparent execution read-view comparison failed ({}): {}",
                    origin == candidate_origin::copy ? "copy" : "replan",
                    message);
    throw duckdb::NotImplementedException(message);
  }
  share_equal_read_view_identities(
    logical_original_views, physical_original_views, *planner->read_views);
  planner->read_views->publish_correspondence(
    op::scan::certificate_evidence_scope::binding_correspondence,
    comparison.correspondence,
    physical_original_views);

  SIRIUS_LOG_INFO("Transparent execution: Sirius physical plan generated successfully");

  return {std::move(plan), std::move(physical_original_views), pin_epoch, distributed_query};
}

}  // namespace sirius::transparent
