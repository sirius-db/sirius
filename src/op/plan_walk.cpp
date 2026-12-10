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

#include "op/plan_walk.hpp"

#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_result_collector.hpp"
#include "sirius/exception.hpp"

namespace sirius::op {

sirius_physical_operator const& plan_walk::plan_root(sirius_physical_operator const& engine_root)
{
  if (engine_root.type == SiriusPhysicalOperatorType::RESULT_COLLECTOR) {
    return engine_root.Cast<sirius_physical_result_collector>().plan;
  }
  return engine_root;
}

void plan_walk::require_plan_root(sirius_physical_operator const& root)
{
  if (root.type == SiriusPhysicalOperatorType::RESULT_COLLECTOR) {
    throw internal_exception("plan_walk: a RESULT_COLLECTOR is not a plan root; use plan_root");
  }
}

std::vector<plan_walk::operator_ref> plan_walk::owned_children(sirius_physical_operator const& op)
{
  std::vector<operator_ref> result;
  result.reserve(op.children.size());
  for (auto const& child : op.children) {
    if (child) { result.emplace_back(*child); }
  }
  return result;
}

bool plan_walk::is_routing_only(sirius_physical_operator const& op) noexcept
{
  // See `sirius_physical_column_data_scan::build_pipelines`: a CTE_SCAN only adds a dependency
  // on its CTE's pipeline and never lands in any pipeline's operators.
  return op.type == SiriusPhysicalOperatorType::CTE_SCAN;
}

}  // namespace sirius::op
