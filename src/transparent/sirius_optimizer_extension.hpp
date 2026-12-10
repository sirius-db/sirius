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

#include <duckdb/optimizer/optimizer_extension.hpp>
#include <duckdb/planner/logical_operator.hpp>

#include <concepts>
#include <cstddef>
#include <exception>
#include <functional>
#include <span>
#include <vector>

namespace sirius::transparent {

/// \brief Pre-optimization hook that classifies the query before optimization can remove scans.
///
/// It decides, while every scan is still in the plan, whether the connection and statement may run
/// on the GPU at all (see should_use_duckdb). It does not change the plan. It used to derive the
/// single-table restrictions implied by an OR-ed multi-table filter, which DuckDB 1.5 missed for
/// TPC-H q19; DuckDB v2's JoinDependentFilterRule derives them itself, and deriving them twice
/// doubled the pushed filters.
void sirius_pre_optimizer_hook(duckdb::OptimizerExtensionInput& input,
                               duckdb::unique_ptr<duckdb::LogicalOperator>& plan);

/// \brief Post-optimization hook that captures the optimized logical plan for GPU execution.
///
/// Copies the optimized logical plan into the connection's per-connection state,
/// stamped with the current planning generation. (The optimizer mask that a
/// pre-hook used to write per query is published once at extension load —
/// publish_transparent_optimizer_mask in sirius_extension.cpp.) OnFinalizePrepare calls
/// create_plan() on this copy — that is the single source of truth for whether Sirius supports the
/// query. If create_plan() throws, we silently fall back to CPU.
void sirius_optimizer_hook(duckdb::OptimizerExtensionInput& input,
                           duckdb::unique_ptr<duckdb::LogicalOperator>& plan);

/// \brief Copy the cardinality estimates of every node in \p from onto the matching node in \p to.
///
/// Walks both trees in lockstep and copies \c estimated_cardinality and
/// \c has_estimated_cardinality. A node whose type or child count differs from its counterpart is
/// left untouched along with its subtree.
///
/// \param from  The tree to read estimates from.
/// \param to    The tree to write estimates to.
/// \return      True if the two trees have the same shape, false if any subtree was skipped.
bool copy_cardinality_estimates(duckdb::LogicalOperator const& from, duckdb::LogicalOperator& to);

/// \brief Copy a logical plan for Sirius's transparent execution path.
///
/// Wraps \c duckdb::LogicalOperator::Copy and then copies the cardinality estimates, which
/// serialization omits, with \c copy_cardinality_estimates. Verified Parquet bind data is copied
/// directly to preserve its pruned file inventory. Serialization also omits DuckDB
/// join-filter metadata, but Sirius discovers targets from plan structure and does not consume
/// that metadata. The original plan remains unchanged for CPU fallback.
///
/// \param plan     The plan to copy. Not consumed.
/// \param context  DuckDB client context for \c LogicalOperator::Copy.
[[nodiscard]] duckdb::unique_ptr<duckdb::LogicalOperator> copy_logical_plan(
  duckdb::LogicalOperator const& plan, duckdb::ClientContext& context);

/// \brief One optional logical-plan rewrite pass in \c sirius_optimizer_hook.
template <typename Plan>
struct optimizer_pass_step {
  char const* name  = "";
  bool enabled      = false;
  std::size_t* stat = nullptr;
  std::function<std::size_t(Plan&)> run;
};

/// \brief Run enabled \p steps in place on a single initial copy from \p make_copy.
///
/// On the normal (non-throwing) path \p make_copy is called once. If step \c i throws
/// \c std::exception, it is marked failed, \p on_step_failure is invoked, \c copy is reset via
/// \p make_copy, and enabled non-failed steps \c < i are replayed before continuing with step
/// \c i + 1.
template <typename Plan, typename MakeCopy, typename OnFailure>
  requires std::invocable<MakeCopy&> && std::same_as<std::invoke_result_t<MakeCopy&>, Plan> &&
           std::invocable<OnFailure&, char const*, std::exception const&>
[[nodiscard]] Plan run_optimizer_passes(std::span<optimizer_pass_step<Plan> const> steps,
                                        MakeCopy&& make_copy,
                                        OnFailure&& on_step_failure)
{
  auto copy = make_copy();
  std::vector<bool> failed(steps.size(), false);
  for (std::size_t i = 0; i < steps.size();) {
    auto const& step = steps[i];
    if (!step.enabled || failed[i]) {
      if (step.stat != nullptr) { *step.stat = 0; }
      ++i;
      continue;
    }
    try {
      auto const count = step.run(copy);
      if (step.stat != nullptr) { *step.stat = count; }
      ++i;
    } catch (std::exception const& e) {
      on_step_failure(step.name, e);
      failed[i] = true;
      if (step.stat != nullptr) { *step.stat = 0; }
      copy = make_copy();
      i    = 0;
    }
  }
  return copy;
}

}  // namespace sirius::transparent
