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

#include "planner/early_plan_rewrite.hpp"

#include "duckdb/execution/expression_executor.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/operator/logical_cross_product.hpp"
#include "duckdb/planner/operator/logical_get.hpp"

#include <algorithm>

namespace sirius::planner::early {

using duckdb::ColumnBinding;
using duckdb::Expression;
using duckdb::ExpressionType;
using duckdb::idx_t;
using duckdb::LogicalOperator;
using duckdb::LogicalOperatorType;
using duckdb::unique_ptr;

void fold_constants(duckdb::ClientContext& context, unique_ptr<Expression>& expression)
{
  if (expression->GetExpressionType() == ExpressionType::VALUE_CONSTANT) { return; }
  if (expression->IsFoldable()) {
    duckdb::Value value;
    if (duckdb::ExpressionExecutor::TryEvaluateScalar(context, *expression, value)) {
      expression = duckdb::make_uniq<duckdb::BoundConstantExpression>(std::move(value));
    }
    return;
  }
  duckdb::ExpressionIterator::EnumerateChildren(
    *expression, [&](unique_ptr<Expression>& child) { fold_constants(context, child); });
}

bool is_plain_scan(flat::leaf const& leaf)
{
  if (leaf.kind != flat::leaf_kind::scan) { return false; }
  auto const& get = leaf.op->Cast<duckdb::LogicalGet>();
  return !get.table_filters.HasFilters() && get.projection_ids.empty() && !get.dynamic_filters &&
         leaf.optional_filters.empty();
}

bool contains(expressions const& predicates, Expression const& wanted)
{
  return std::ranges::any_of(
    predicates, [&](auto const& predicate) { return flat::same_predicate(*predicate, wanted); });
}

std::set<leaf_column> columns_of(Expression const& expression)
{
  std::set<leaf_column> columns;
  for (auto const& binding : flat::columns_read(expression)) {
    columns.emplace(binding.table_index.index, binding.column_index);
  }
  return columns;
}

namespace {

/// The owner of each scan below @p node, some of whose children may have been taken.
void collect_scans(unique_ptr<LogicalOperator>& node,
                   std::vector<unique_ptr<LogicalOperator>*>& scans)
{
  if (!node) { return; }
  if (node->type == LogicalOperatorType::LOGICAL_GET) { scans.push_back(&node); }
  for (auto& child : node->children) {
    collect_scans(child, scans);
  }
}

}  // namespace

scan_reads::scan_reads(flat::flat_tree const& tree)
{
  for (auto const& leaf : tree.leaves) {
    auto const& get = leaf.op->Cast<duckdb::LogicalGet>();
    auto& scan      = scans_.emplace_back(leaf.op, std::vector<idx_t>{}, 0);
    for (idx_t slot = 0; slot < get.GetColumnIds().size(); ++slot) {
      scan.slots.push_back(*flat::base_column(get, slot));
    }
    scan.present = scan.slots.size();
  }
}

ColumnBinding scan_reads::read(ColumnBinding column)
{
  auto& scan       = scans_[column.table_index.index];
  idx_t const base = column.column_index;
  auto const found = std::ranges::find(scan.slots, base);
  idx_t const slot = found - scan.slots.begin();
  if (found == scan.slots.end()) { scan.slots.push_back(base); }
  return ColumnBinding(scan.op->Cast<duckdb::LogicalGet>().table_index,
                       duckdb::ProjectionIndex(slot));
}

unique_ptr<LogicalOperator> scan_reads::take(unique_ptr<LogicalOperator>& subtree)
{
  std::vector<unique_ptr<LogicalOperator>*> owners;
  collect_scans(subtree, owners);
  unique_ptr<LogicalOperator> product;
  for (auto const& scan : scans_) {
    auto* const owner = *std::ranges::find(owners, scan.op, [](auto* o) { return o->get(); });
    for (auto slot = scan.present; slot < scan.slots.size(); ++slot) {
      (*owner)->Cast<duckdb::LogicalGet>().AddColumnId(scan.slots[slot]);
    }
    product = product ? duckdb::LogicalCrossProduct::Create(std::move(product), std::move(*owner))
                      : std::move(*owner);
  }
  return product;
}

}  // namespace sirius::planner::early
