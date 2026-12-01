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
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_materialized_cte.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "planner/sirius_plan_flat_tree.hpp"

#include <algorithm>
#include <cstddef>
#include <map>
#include <string>

namespace sirius::planner::rewrite {

using duckdb::ColumnBinding;
using duckdb::Expression;
using duckdb::ExpressionClass;
using duckdb::ExpressionType;
using duckdb::LogicalOperator;
using duckdb::LogicalOperatorType;
using duckdb::LogicalType;
using duckdb::ProjectionIndex;
using duckdb::unique_ptr;
using flat::base_column;
using flat::binding_of;
using flat::column;
using flat::is_column;

std::optional<ColumnBinding> see_through(
  std::vector<duckdb::LogicalProjection const*> const& projections, ColumnBinding binding)
{
  for (auto const* projection : projections) {
    if (!(binding.table_index == projection->table_index)) { continue; }
    if (binding.column_index >= projection->expressions.size() ||
        !is_column(*projection->expressions[binding.column_index])) {
      return std::nullopt;
    }
    binding = binding_of(*projection->expressions[binding.column_index]);
  }
  return binding;
}

std::optional<peeled_scan> peel_scan(unique_ptr<LogicalOperator>& root)
{
  peeled_scan scan;
  auto* owner = &root;
  for (;; owner = &(*owner)->children[0]) {
    if ((*owner)->type == LogicalOperatorType::LOGICAL_FILTER && (*owner)->children.size() == 1) {
      for (auto const& expression : (*owner)->expressions) {
        scan.predicates.push_back(expression->Copy());
      }
    } else if ((*owner)->type == LogicalOperatorType::LOGICAL_PROJECTION) {
      scan.projections.push_back(&(*owner)->Cast<duckdb::LogicalProjection>());
    } else {
      break;
    }
  }
  bool resolved = true;
  for (auto& predicate : scan.predicates) {
    duckdb::ExpressionIterator::VisitExpressionClassMutable(
      predicate, ExpressionClass::BOUND_COLUMN_REF, [&](unique_ptr<Expression>& leaf) {
        auto const below = see_through(scan.projections, binding_of(*leaf));
        resolved         = resolved && below;
        if (below) { leaf = column(leaf->GetReturnType(), *below); }
      });
  }
  if (!resolved) { return std::nullopt; }
  if ((*owner)->type != LogicalOperatorType::LOGICAL_GET || !(*owner)->children.empty()) {
    return std::nullopt;
  }
  scan.get       = &(*owner)->Cast<duckdb::LogicalGet>();
  scan.get_owner = owner;
  if (scan.get->table_filters.HasMultiColumnFilters()) { return std::nullopt; }
  for (auto const& entry : scan.get->table_filters) {
    auto const slot = entry.GetIndex().GetIndex();
    auto const base = base_column(*scan.get, slot);
    if (!base) { return std::nullopt; }
    auto const tested = column(scan.get->returned_types[*base],
                               ColumnBinding(scan.get->table_index, ProjectionIndex(slot)));
    scan.predicates.push_back(entry.Filter().ToExpression(*tested));
  }
  return scan;
}

duckdb::idx_t widen(duckdb::LogicalGet& get, duckdb::idx_t base)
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

bool reads_only(Expression const& expression, duckdb::LogicalGet const& get)
{
  bool ok = true;
  duckdb::ExpressionIterator::VisitExpressionClass(
    expression, ExpressionClass::BOUND_COLUMN_REF, [&](Expression const& leaf) {
      auto const binding = binding_of(leaf);
      ok = ok && binding.table_index == get.table_index && base_column(get, binding.column_index);
    });
  return ok;
}

unique_ptr<Expression> move_onto(unique_ptr<Expression> expression,
                                 duckdb::LogicalGet const& from,
                                 duckdb::LogicalGet& to)
{
  return rebind_columns(std::move(expression), [&](ColumnBinding binding) {
    auto const base = *base_column(from, binding.column_index);
    return ColumnBinding(to.table_index, ProjectionIndex(widen(to, base)));
  });
}

unique_ptr<Expression> unary(ExpressionType type, unique_ptr<Expression> operand)
{
  auto result = duckdb::make_uniq<duckdb::BoundOperatorExpression>(type, LogicalType::BOOLEAN);
  result->GetChildrenMutable().push_back(std::move(operand));
  return result;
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

namespace {

/**
 * @brief Collect the optional filters among the terms of a scan's pushed-down filter
 *
 * @param filter Pushed-down filter, a conjunction of terms or a single term
 * @param out    Receives the optional terms of @p filter
 */
void collect_optional_terms(Expression const& filter, std::vector<Expression const*>& out)
{
  if (duckdb::ExpressionFilter::IsRootOptionalExpression(filter)) {
    out.push_back(&filter);
    return;
  }
  if (filter.GetExpressionType() != ExpressionType::CONJUNCTION_AND) { return; }
  for (auto const& term : filter.Cast<duckdb::BoundConjunctionExpression>().GetChildren()) {
    collect_optional_terms(*term, out);
  }
}

/**
 * @brief Split a scan's pushed-down filter into its terms, leaving out the optional ones not in
 * @p allowed
 *
 * @param filter  Pushed-down filter, a conjunction of terms or a single term
 * @param allowed Optional terms to keep
 * @param out     Receives the terms of @p filter to keep
 */
void keep_terms(unique_ptr<Expression> filter,
                std::span<Expression const* const> allowed,
                duckdb::vector<unique_ptr<Expression>>& out)
{
  if (duckdb::ExpressionFilter::IsRootOptionalExpression(*filter)) {
    if (std::ranges::any_of(allowed,
                            [&](Expression const* other) { return filter->Equals(*other); })) {
      out.push_back(std::move(filter));
    }
    return;
  }
  if (filter->GetExpressionType() != ExpressionType::CONJUNCTION_AND) {
    out.push_back(std::move(filter));
    return;
  }
  for (auto& term : filter->Cast<duckdb::BoundConjunctionExpression>().GetChildrenMutable()) {
    keep_terms(std::move(term), allowed, out);
  }
}

}  // namespace

void keep_shared_optional_filters(duckdb::LogicalGet& kept, duckdb::LogicalGet const& dropped)
{
  std::map<duckdb::idx_t, std::vector<Expression const*>> dropped_optional;
  for (auto const& entry : dropped.table_filters) {
    auto const& filter = entry.Filter();
    auto const base    = base_column(dropped, entry.GetIndex().GetIndex());
    if (base && filter.filter_type == duckdb::TableFilterType::EXPRESSION_FILTER &&
        filter.Cast<duckdb::ExpressionFilter>().expr) {
      collect_optional_terms(*filter.Cast<duckdb::ExpressionFilter>().expr,
                             dropped_optional[*base]);
    }
  }

  std::vector<ProjectionIndex> filtered;
  for (auto const& entry : kept.table_filters) {
    if (entry.Filter().filter_type == duckdb::TableFilterType::EXPRESSION_FILTER) {
      filtered.push_back(entry.GetIndex());
    }
  }
  for (auto const slot : filtered) {
    auto& expression =
      kept.table_filters.GetFilterByColumnIndexMutable(slot).Cast<duckdb::ExpressionFilter>().expr;
    if (!expression) { continue; }
    std::span<Expression const* const> allowed;
    if (auto const base = base_column(kept, slot.GetIndex())) {
      if (auto const found = dropped_optional.find(*base); found != dropped_optional.end()) {
        allowed = found->second;
      }
    }
    duckdb::vector<unique_ptr<Expression>> terms;
    keep_terms(std::move(expression), allowed, terms);
    if (terms.empty()) {
      kept.table_filters.RemoveFilterByColumnIndex(slot);
    } else if (terms.size() == 1) {
      expression = std::move(terms[0]);
    } else {
      auto conjunction =
        duckdb::make_uniq<duckdb::BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
      conjunction->GetChildrenMutable() = std::move(terms);
      expression                        = std::move(conjunction);
    }
  }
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
