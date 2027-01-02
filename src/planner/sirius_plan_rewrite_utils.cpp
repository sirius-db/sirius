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

#include "planner/sirius_plan_rewrite_utils.hpp"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_materialized_cte.hpp"
#include "planner/sirius_plan_flat_tree.hpp"

#include <algorithm>
#include <cstddef>
#include <string>

namespace sirius::planner::rewrite {

using duckdb::Expression;
using duckdb::ExpressionClass;
using duckdb::ExpressionType;
using duckdb::LogicalOperator;
using duckdb::ProjectionIndex;
using duckdb::unique_ptr;
using flat::base_column;

duckdb::idx_t ensure_scan_column(duckdb::LogicalGet& get, duckdb::idx_t base)
{
  auto& ids          = get.GetMutableColumnIds();
  duckdb::idx_t slot = 0;
  while (slot < ids.size() && base_column(get, slot) != base) {
    ++slot;
  }
  if (slot == ids.size()) { ids.push_back(duckdb::ColumnIndex(base)); }
  auto& projected = get.projection_ids;
  if (!projected.empty() &&
      std::find(projected.begin(), projected.end(), ProjectionIndex(slot)) == projected.end()) {
    projected.push_back(ProjectionIndex(slot));
  }
  return slot;
}

unique_ptr<Expression> combine_conditions(ExpressionType type,
                                          unique_ptr<Expression> a,
                                          unique_ptr<Expression> b)
{
  if (!a) { return b; }
  return duckdb::make_uniq<duckdb::BoundConjunctionExpression>(type, std::move(a), std::move(b));
}

duckdb::BoundAggregateExpression const* plain_aggregate(Expression const& expression)
{
  if (expression.GetExpressionClass() != ExpressionClass::BOUND_AGGREGATE) { return nullptr; }
  auto const& aggregate = expression.Cast<duckdb::BoundAggregateExpression>();
  if (aggregate.IsDistinct() || aggregate.GetFilter() || aggregate.GetOrderBys()) {
    return nullptr;
  }
  return &aggregate;
}

std::optional<std::vector<bool>> match_predicates(std::span<unique_ptr<Expression> const> subset,
                                                  std::span<unique_ptr<Expression> const> superset)
{
  std::vector<bool> paired(superset.size(), false);
  for (auto const& predicate : subset) {
    bool found = false;
    for (std::size_t i = 0; i < superset.size() && !found; ++i) {
      if (!paired[i] && flat::same_predicate(*predicate, *superset[i])) {
        paired[i] = found = true;
      }
    }
    if (!found) { return std::nullopt; }
  }
  return paired;
}

unique_ptr<duckdb::LogicalCTERef> cte_scan(duckdb::TableIndex scan_index,
                                           duckdb::TableIndex cte_index,
                                           LogicalOperator const& rows,
                                           std::string_view name_prefix)
{
  duckdb::vector<duckdb::Identifier> names;
  for (std::size_t i = 0; i < rows.types.size(); ++i) {
    names.emplace_back(std::string{name_prefix} + std::to_string(i));
  }
  auto scan = duckdb::make_uniq<duckdb::LogicalCTERef>(scan_index, cte_index, rows.types, names);
  scan->SetEstimatedCardinality(rows.estimated_cardinality);
  return scan;
}

unique_ptr<LogicalOperator> materialize(std::string_view name_prefix,
                                        duckdb::TableIndex cte_index,
                                        unique_ptr<LogicalOperator> definition,
                                        unique_ptr<LogicalOperator> consumer)
{
  auto const column_count         = definition->types.size();
  auto const estimate             = consumer->estimated_cardinality;
  unique_ptr<LogicalOperator> cte = duckdb::make_uniq<duckdb::LogicalMaterializedCTE>(
    duckdb::Identifier(std::string{name_prefix} + std::to_string(cte_index.index)),
    cte_index,
    column_count,
    std::move(definition),
    std::move(consumer),
    duckdb::CTEMaterialize::CTE_MATERIALIZE_ALWAYS);
  cte->SetEstimatedCardinality(estimate);
  cte->ResolveOperatorTypes();
  return cte;
}

}  // namespace sirius::planner::rewrite
