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

#include "planner/equal_join_sharing.hpp"

#include "duckdb/optimizer/column_binding_replacer.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_materialized_cte.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "log/logging.hpp"
#include "planner/sirius_plan_flat_tree.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sirius::planner {

namespace {

using duckdb::ColumnBinding;
using duckdb::idx_t;
using duckdb::LogicalOperator;
using duckdb::LogicalOperatorType;
using duckdb::TableIndex;
using duckdb::unique_ptr;

/// Whether a new CTE may wrap @p slot with both of its children as readers.
///  - a CTE's definition and consumer are scopes of their own
///  - a recursive CTE runs its parts once per iteration,
///  - a delim join feeds duplicate-eliminated left keys into its right child
///  - a positional join pairs rows by an order a CTE does not keep.
bool can_hold_cte(LogicalOperator const& slot)
{
  switch (slot.type) {
    case LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
    case LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
    case LogicalOperatorType::LOGICAL_DELIM_JOIN:
    case LogicalOperatorType::LOGICAL_POSITIONAL_JOIN: return false;
    default: return slot.children.size() == 2;
  }
}

/// An inner-join region: the first operator with other than one child below a child of the slot,
/// with the rows it holds.
struct region {
  unique_ptr<LogicalOperator>* owner;
  flat::flat_tree tree;
};

/// The owner of the first operator with other than one child below @p child, when that operator is
/// an inner join or cross product.
unique_ptr<LogicalOperator>* region_root(unique_ptr<LogicalOperator>& child)
{
  auto* owner = &child;
  while ((*owner)->children.size() == 1) {
    owner = &(*owner)->children[0];
  }
  auto const& root = **owner;
  if (root.type == LogicalOperatorType::LOGICAL_CROSS_PRODUCT ||
      (root.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
       root.Cast<duckdb::LogicalComparisonJoin>().join_type == duckdb::JoinType::INNER)) {
    return owner;
  }
  return nullptr;
}

/// The region owned by @p owner (a `region_root`), when it joins at least two scans whose
/// predicates and columns `flat::flatten` expresses over them, none of which can throw.
std::optional<region> region_at(unique_ptr<LogicalOperator>* owner)
{
  region found{owner, {}};
  // Flattening forgets where in a region an expression is evaluated, and sharing keeps only the
  // kept region's evaluation. The other region may evaluate the same expression at another point
  // relative to a join that removes rows, such as after it, where a row that makes it throw (a
  // cast, a division) never reaches it
  if (!flat::flatten(**owner, found.tree, nullptr) || found.tree.leaves.size() < 2 ||
      !std::ranges::all_of(
        found.tree.leaves,
        [](flat::leaf const& leaf) { return leaf.kind == flat::leaf_kind::scan; }) ||
      flat::can_throw(found.tree)) {
    return std::nullopt;
  }
  return found;
}

/// The whole edit, computed before anything changes.
struct sharing {
  unique_ptr<LogicalOperator>* kept;     ///< Owner of the region that becomes the CTE definition
  unique_ptr<LogicalOperator>* dropped;  ///< Owner of the region a CTE read replaces
  duckdb::vector<ColumnBinding> kept_bindings;
  duckdb::vector<ColumnBinding> dropped_bindings;
  duckdb::vector<duckdb::LogicalType> kept_types;
  duckdb::vector<duckdb::LogicalType> dropped_types;
  std::vector<idx_t> dropped_from;  ///< Dropped output `i` is kept output `dropped_from[i]`
  std::vector<std::pair<duckdb::LogicalGet*, duckdb::LogicalGet const*>> paired_scans;
};

void collect_optional_terms(duckdb::Expression const& expr,
                            std::vector<duckdb::Expression const*>& out)
{
  if (duckdb::ExpressionFilter::IsRootOptionalExpression(expr)) {
    out.push_back(&expr);
    return;
  }
  if (expr.GetExpressionType() == duckdb::ExpressionType::CONJUNCTION_AND) {
    for (auto const& child : expr.Cast<duckdb::BoundConjunctionExpression>().GetChildren()) {
      collect_optional_terms(*child, out);
    }
  }
}

bool contains_optional_term(duckdb::Expression const& expr)
{
  if (duckdb::ExpressionFilter::IsRootOptionalExpression(expr)) { return true; }
  if (expr.GetExpressionType() != duckdb::ExpressionType::CONJUNCTION_AND) { return false; }
  return std::ranges::any_of(
    expr.Cast<duckdb::BoundConjunctionExpression>().GetChildren(),
    [](unique_ptr<duckdb::Expression> const& child) { return contains_optional_term(*child); });
}

void filter_optional_terms(unique_ptr<duckdb::Expression> expr,
                           std::span<duckdb::Expression const* const> allowed_optionals,
                           duckdb::vector<unique_ptr<duckdb::Expression>>& out)
{
  if (duckdb::ExpressionFilter::IsRootOptionalExpression(*expr)) {
    if (std::ranges::any_of(allowed_optionals, [&](duckdb::Expression const* other) {
          return flat::same_expression(*expr, *other);
        })) {
      out.push_back(std::move(expr));
    }
    return;
  }
  if (expr->GetExpressionType() != duckdb::ExpressionType::CONJUNCTION_AND) {
    out.push_back(std::move(expr));
    return;
  }
  for (auto& child : expr->Cast<duckdb::BoundConjunctionExpression>().GetChildrenMutable()) {
    filter_optional_terms(std::move(child), allowed_optionals, out);
  }
}

/// Keep an optional filter term on @p kept_get only when @p dropped_get carries an equal optional
/// filter on the same base column.
void intersect_optional_filters(duckdb::LogicalGet& kept_get, duckdb::LogicalGet const& dropped_get)
{
  std::vector<duckdb::ProjectionIndex> columns_with_optionals;
  for (auto const& entry : kept_get.table_filters) {
    if (entry.Filter().filter_type != duckdb::TableFilterType::EXPRESSION_FILTER) { continue; }
    auto const& expr_filter = entry.Filter().Cast<duckdb::ExpressionFilter>();
    if (expr_filter.expr && contains_optional_term(*expr_filter.expr)) {
      columns_with_optionals.push_back(entry.GetIndex());
    }
  }
  if (columns_with_optionals.empty()) { return; }

  std::unordered_map<idx_t, std::vector<duckdb::Expression const*>> dropped_by_base;
  for (auto const& entry : dropped_get.table_filters) {
    if (entry.Filter().filter_type != duckdb::TableFilterType::EXPRESSION_FILTER) { continue; }
    auto const base = flat::base_column(dropped_get, entry.GetIndex().GetIndex());
    if (!base) { continue; }
    auto const& expr_filter = entry.Filter().Cast<duckdb::ExpressionFilter>();
    if (expr_filter.expr) { collect_optional_terms(*expr_filter.expr, dropped_by_base[*base]); }
  }

  for (auto const col_idx : columns_with_optionals) {
    auto const base = flat::base_column(kept_get, col_idx.GetIndex());
    std::span<duckdb::Expression const* const> allowed;
    if (base) {
      if (auto const it = dropped_by_base.find(*base); it != dropped_by_base.end()) {
        allowed = it->second;
      }
    }
    auto& expr_filter = kept_get.table_filters.GetFilterByColumnIndexMutable(col_idx)
                          .Cast<duckdb::ExpressionFilter>();
    duckdb::vector<unique_ptr<duckdb::Expression>> surviving;
    filter_optional_terms(std::move(expr_filter.expr), allowed, surviving);
    if (surviving.empty()) {
      kept_get.table_filters.RemoveFilterByColumnIndex(col_idx);
    } else if (surviving.size() == 1) {
      expr_filter.expr = std::move(surviving[0]);
    } else {
      auto conj = duckdb::make_uniq<duckdb::BoundConjunctionExpression>(
        duckdb::ExpressionType::CONJUNCTION_AND);
      conj->GetChildrenMutable() = std::move(surviving);
      expr_filter.expr           = std::move(conj);
    }
  }
}

/// Whether @p candidate has cardinality estimates on its root and every leaf scan, and does not
/// estimate more output rows than its largest leaf scan.
bool non_expanding(region const& candidate)
{
  auto const& root = **candidate.owner;
  if (!root.has_estimated_cardinality || candidate.tree.leaves.empty()) { return false; }
  idx_t max_leaf_scan_cardinality = 0;
  for (auto const& leaf : candidate.tree.leaves) {
    if (!leaf.op->has_estimated_cardinality) { return false; }
    max_leaf_scan_cardinality = std::max(max_leaf_scan_cardinality, leaf.op->estimated_cardinality);
  }
  return root.estimated_cardinality <= max_leaf_scan_cardinality;
}

/// The edit that keeps @p kept, when it is non-expanding and outputs every column of @p dropped.
/// @p leaf_of maps each leaf of @p dropped to the leaf of @p kept that reads the same rows.
std::optional<sharing> orient(region const& kept,
                              region const& dropped,
                              std::span<std::size_t const> leaf_of)
{
  if (!non_expanding(kept)) { return std::nullopt; }
  auto& kept_root    = **kept.owner;
  auto& dropped_root = **dropped.owner;
  sharing edit{kept.owner,
               dropped.owner,
               kept_root.GetColumnBindings(),
               dropped_root.GetColumnBindings(),
               {},
               {},
               {},
               {}};
  if (edit.kept_bindings.empty() || edit.dropped_bindings.empty()) { return std::nullopt; }
  edit.paired_scans.reserve(dropped.tree.leaves.size());
  for (std::size_t i = 0; i < dropped.tree.leaves.size(); ++i) {
    edit.paired_scans.emplace_back(&kept.tree.leaves[leaf_of[i]].op->Cast<duckdb::LogicalGet>(),
                                   &dropped.tree.leaves[i].op->Cast<duckdb::LogicalGet>());
  }
  std::vector<duckdb::Expression const*> kept_values;
  kept_values.reserve(edit.kept_bindings.size());
  edit.kept_types.reserve(edit.kept_bindings.size());
  for (auto const& binding : edit.kept_bindings) {
    auto const value = kept.tree.columns.find(binding);
    if (value == kept.tree.columns.end()) { return std::nullopt; }
    kept_values.push_back(value->second.get());
    edit.kept_types.push_back(value->second->GetReturnType());
  }
  edit.dropped_types.reserve(edit.dropped_bindings.size());
  edit.dropped_from.reserve(edit.dropped_bindings.size());
  for (std::size_t i = 0; i < edit.dropped_bindings.size(); ++i) {
    auto const value = dropped.tree.columns.find(edit.dropped_bindings[i]);
    if (value == dropped.tree.columns.end()) { return std::nullopt; }
    auto const dropped_type = value->second->GetReturnType();
    auto const wanted       = flat::remap_leaves(*value->second, leaf_of);
    std::optional<idx_t> source;
    for (std::size_t j = 0; j < kept_values.size() && !source; ++j) {
      if (edit.kept_types[j] == dropped_type && flat::same_expression(*kept_values[j], *wanted)) {
        source = j;
      }
    }
    if (!source) { return std::nullopt; }
    edit.dropped_types.push_back(dropped_type);
    edit.dropped_from.push_back(*source);
  }
  return edit;
}

/// The edit for @p slot, or nullopt when its children do not lead to two regions holding the same
/// rows, one of which outputs every column of the other.
std::optional<sharing> match(duckdb::ClientContext& context, LogicalOperator& slot)
{
  if (!can_hold_cte(slot)) { return std::nullopt; }
  // Check both roots before flattening either.
  auto* const left_root  = region_root(slot.children[0]);
  auto* const right_root = region_root(slot.children[1]);
  if (!left_root || !right_root) { return std::nullopt; }
  auto left = region_at(left_root);
  if (!left) { return std::nullopt; }
  auto right = region_at(right_root);
  if (!right) { return std::nullopt; }
  auto const right_to_left = flat::same_relation(context, left->tree, right->tree);
  if (!right_to_left) { return std::nullopt; }
  if (!non_expanding(*left) && !non_expanding(*right)) {
    SIRIUS_LOG_DEBUG(
      "[equal join sharing] not applied under {}: join estimated cardinality exceeds its largest "
      "leaf scan or lacks cardinality estimates",
      slot.GetName());
    return std::nullopt;
  }
  if (auto edit = orient(*left, *right, *right_to_left)) { return edit; }
  std::vector<std::size_t> left_to_right(right_to_left->size());
  for (std::size_t i = 0; i < right_to_left->size(); ++i) {
    left_to_right[(*right_to_left)[i]] = i;
  }
  if (auto edit = orient(*right, *left, left_to_right)) { return edit; }
  SIRIUS_LOG_DEBUG(
    "[equal join sharing] not applied under {}: no non-expanding join region outputs every column "
    "of the other",
    slot.GetName());
  return std::nullopt;
}

/// Make @p edit's kept region the definition of a new CTE around @p slot, read in place of both
/// regions, and point every reference above them at the reads.
void apply(unique_ptr<LogicalOperator>& slot,
           unique_ptr<LogicalOperator>& plan,
           sharing const& edit,
           duckdb::Binder& binder)
{
  auto const cte          = binder.GenerateTableIndex();
  auto const kept_read    = binder.GenerateTableIndex();
  auto const dropped_read = binder.GenerateTableIndex();
  auto const projection   = binder.GenerateTableIndex();
  auto const name         = "__sirius_shared_join_" + std::to_string(cte.index);
  duckdb::vector<duckdb::Identifier> names;
  for (std::size_t i = 0; i < edit.kept_types.size(); ++i) {
    names.emplace_back(name + "_" + std::to_string(i));
  }
  auto const read = [&](TableIndex index, idx_t estimate) {
    auto ref   = duckdb::make_uniq<duckdb::LogicalCTERef>(index, cte, edit.kept_types, names);
    ref->types = edit.kept_types;
    ref->SetEstimatedCardinality(estimate);
    return ref;
  };

  auto definition = std::move(*edit.kept);
  auto removed    = std::move(*edit.dropped);
  for (auto const& [kept_scan, dropped_scan] : edit.paired_scans) {
    intersect_optional_filters(*kept_scan, *dropped_scan);
  }
  auto const dropped_est = removed->has_estimated_cardinality ? removed->estimated_cardinality
                                                              : definition->estimated_cardinality;
  *edit.kept             = read(kept_read, definition->estimated_cardinality);
  duckdb::vector<unique_ptr<duckdb::Expression>> columns;
  for (std::size_t i = 0; i < edit.dropped_types.size(); ++i) {
    columns.push_back(
      flat::column(edit.dropped_types[i],
                   ColumnBinding(dropped_read, duckdb::ProjectionIndex(edit.dropped_from[i]))));
  }
  auto rebuilt   = duckdb::make_uniq<duckdb::LogicalProjection>(projection, std::move(columns));
  rebuilt->types = edit.dropped_types;
  rebuilt->children.push_back(read(dropped_read, dropped_est));
  rebuilt->SetEstimatedCardinality(dropped_est);
  *edit.dropped = std::move(rebuilt);

  if (definition->types.empty()) { definition->ResolveOperatorTypes(); }
  if (slot->types.empty()) { slot->ResolveOperatorTypes(); }
  auto* const definition_root      = definition.get();
  auto const consumer_has_estimate = slot->has_estimated_cardinality;
  auto const consumer_estimate     = slot->estimated_cardinality;
  slot                             = duckdb::make_uniq<duckdb::LogicalMaterializedCTE>(
    duckdb::Identifier(name),
    cte,
    edit.kept_types.size(),
    std::move(definition),
    std::move(slot),
    duckdb::CTEMaterialize::CTE_MATERIALIZE_ALWAYS);
  slot->types = slot->children[1]->types;
  if (consumer_has_estimate) { slot->SetEstimatedCardinality(consumer_estimate); }

  // Every target binding is new, so no replacement can feed another.
  duckdb::ColumnBindingReplacer replacer;
  replacer.stop_operator = definition_root;
  for (std::size_t j = 0; j < edit.kept_bindings.size(); ++j) {
    replacer.replacement_bindings.emplace_back(
      edit.kept_bindings[j], ColumnBinding(kept_read, duckdb::ProjectionIndex(j)));
  }
  for (std::size_t i = 0; i < edit.dropped_bindings.size(); ++i) {
    replacer.replacement_bindings.emplace_back(
      edit.dropped_bindings[i], ColumnBinding(projection, duckdb::ProjectionIndex(i)));
  }
  replacer.BuildIndex();
  replacer.VisitOperator(*plan);
}

struct sharer {
  duckdb::ClientContext& context;
  duckdb::Binder& binder;
  unique_ptr<LogicalOperator>& plan;
  std::size_t shared = 0;

  /// Post-order, so that a slot is matched after everything below it. A rewritten slot is a CTE,
  /// which no region contains, so no region is shared twice.
  void visit(unique_ptr<LogicalOperator>& node)
  {
    if (node->type == LogicalOperatorType::LOGICAL_RECURSIVE_CTE) { return; }
    for (auto& child : node->children) {
      visit(child);
    }
    if (auto const edit = match(context, *node)) {
      apply(node, plan, *edit, binder);
      ++shared;
    }
  }
};

}  // namespace

std::size_t share_equal_joins(duckdb::ClientContext& context,
                              duckdb::Binder& binder,
                              unique_ptr<LogicalOperator>& plan)
{
  sharer pass{context, binder, plan};
  pass.visit(plan);
  if (pass.shared > 0) {
    SIRIUS_LOG_INFO(
      "[equal join sharing] Computed {} pair(s) of equal joins once, as a materialized CTE read in "
      "both places",
      pass.shared);
  }
  return pass.shared;
}

}  // namespace sirius::planner
