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

#include "duckdb/common/exception.hpp"
#include "duckdb/planner/operator/logical_limit.hpp"
#include "helper/type_conversions.hpp"
#include "op/sirius_physical_limit.hpp"
#include "planner/sirius_physical_plan_generator.hpp"

namespace sirius::planner {

duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_plan(duckdb::LogicalLimit& op)
{
  D_ASSERT(op.children.size() == 1);

  auto plan = create_plan(*op.children[0]);

  using duckdb::LimitNodeType;
  if (op.limit_val.Type() == LimitNodeType::CONSTANT_PERCENTAGE ||
      op.limit_val.Type() == LimitNodeType::EXPRESSION_PERCENTAGE) {
    throw duckdb::NotImplementedException("Percentage limit not supported in GPU");
  }
  if (op.limit_val.Type() == LimitNodeType::UNSET) {
    throw duckdb::NotImplementedException("OFFSET without LIMIT is not supported on the GPU");
  }
  if (op.limit_val.Type() != LimitNodeType::CONSTANT_VALUE ||
      (op.offset_val.Type() != LimitNodeType::CONSTANT_VALUE &&
       op.offset_val.Type() != LimitNodeType::UNSET)) {
    throw duckdb::NotImplementedException("Streaming limit requires constant limit/offset");
  }

  sirius::op::limit_spec spec{.limit = op.limit_val.GetConstantValue()};
  if (op.offset_val.Type() == LimitNodeType::CONSTANT_VALUE) {
    spec.offset = op.offset_val.GetConstantValue();
  }

  // GPU expansion selects the inline variant once the child's output order is known.
  auto limit = duckdb::make_uniq<sirius::op::sirius_physical_streaming_limit>(
    sirius::from_duckdb_vec(op.types), spec, op.estimated_cardinality, true);
  limit->children.push_back(std::move(plan));
  return limit;
}

}  // namespace sirius::planner
