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

/// Whether a new CTE may wrap @p slot with both of its children as readers. A CTE's definition and
/// consumer are scopes of their own, a recursive CTE runs its parts once per iteration, and a
/// positional join pairs rows by an order a CTE does not keep.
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

/// A scan whose rows are drawn at random: two reads of it are not the same rows.
bool sampled(flat::leaf const& leaf)
{
  return leaf.op->Cast<duckdb::LogicalGet>().extra_info.sample_options != nullptr;
}

/// The region below @p child, when it is an inner join or cross product of at least two scans whose
/// predicates and columns `flat::flatten` expresses over them.
std::optional<region> region_below(unique_ptr<LogicalOperator>& child)
{
  auto* owner = &child;
  while ((*owner)->children.size() == 1) {
    owner = &(*owner)->children[0];
  }
  auto& root = **owner;
  if (root.type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT &&
      !(root.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
        root.Cast<duckdb::LogicalComparisonJoin>().join_type == duckdb::JoinType::INNER)) {
    return std::nullopt;
  }
  region found{owner, {}};
  root.ResolveOperatorTypes();
  if (!flat::flatten(root, found.tree, nullptr) || found.tree.leaves.size() < 2 ||
      !std::ranges::all_of(found.tree.leaves, [](flat::leaf const& leaf) {
        return leaf.kind == flat::leaf_kind::scan && !sampled(leaf);
      })) {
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
};

/// The edit that keeps @p kept, when it outputs every column of @p dropped. @p leaf_of maps each
/// leaf of @p dropped to the leaf of @p kept that reads the same rows.
std::optional<sharing> orient(region const& kept,
                              region const& dropped,
                              std::span<std::size_t const> leaf_of)
{
  auto& kept_root    = **kept.owner;
  auto& dropped_root = **dropped.owner;
  sharing edit{kept.owner,
               dropped.owner,
               kept_root.GetColumnBindings(),
               dropped_root.GetColumnBindings(),
               kept_root.types,
               dropped_root.types,
               {}};
  // A CTE needs a column, and each binding needs its type.
  if (edit.kept_bindings.empty() || edit.kept_bindings.size() != edit.kept_types.size() ||
      edit.dropped_bindings.size() != edit.dropped_types.size()) {
    return std::nullopt;
  }
  std::vector<duckdb::Expression const*> kept_values;
  kept_values.reserve(edit.kept_bindings.size());
  for (auto const& binding : edit.kept_bindings) {
    auto const value = kept.tree.columns.find(binding);
    if (value == kept.tree.columns.end()) { return std::nullopt; }
    kept_values.push_back(value->second.get());
  }
  edit.dropped_from.reserve(edit.dropped_bindings.size());
  for (std::size_t i = 0; i < edit.dropped_bindings.size(); ++i) {
    auto const value = dropped.tree.columns.find(edit.dropped_bindings[i]);
    if (value == dropped.tree.columns.end()) { return std::nullopt; }
    auto const wanted = flat::remap_leaves(*value->second, leaf_of);
    std::optional<idx_t> source;
    for (std::size_t j = 0; j < kept_values.size() && !source; ++j) {
      if (edit.kept_types[j] == edit.dropped_types[i] &&
          flat::same_expression(*kept_values[j], *wanted)) {
        source = j;
      }
    }
    if (!source) { return std::nullopt; }
    edit.dropped_from.push_back(*source);
  }
  return edit;
}

/// The edit for @p slot, or nullopt when its children do not lead to two regions holding the same
/// rows, one of which outputs every column of the other.
std::optional<sharing> match(duckdb::ClientContext& context, LogicalOperator& slot)
{
  if (!can_hold_cte(slot)) { return std::nullopt; }
  auto left = region_below(slot.children[0]);
  if (!left) { return std::nullopt; }
  auto right = region_below(slot.children[1]);
  if (!right) { return std::nullopt; }
  // From here on both children are join regions, which makes a refusal worth a debug line.
  auto const right_to_left = flat::same_relation(context, left->tree, right->tree);
  if (!right_to_left) {
    SIRIUS_LOG_DEBUG(
      "[equal join sharing] not applied under {}: the two join regions do not hold the same rows",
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
    "[equal join sharing] not applied under {}: neither join region outputs every column of the "
    "other",
    slot.GetName());
  return std::nullopt;
}

/// Table indexes no operator of the plan uses, from at least a floor upwards.
class table_index_source {
 public:
  table_index_source(LogicalOperator const& plan, idx_t floor) : next_(std::max(floor, bound(plan)))
  {
  }

  [[nodiscard]] TableIndex next() noexcept { return TableIndex(next_++); }

 private:
  /// One past the largest table index @p op or an operator below it uses.
  static idx_t bound(LogicalOperator const& op)
  {
    idx_t result = 0;
    for (auto const index : op.GetTableIndex()) {
      result = std::max(result, index.index + 1);
    }
    if (op.type == LogicalOperatorType::LOGICAL_CTE_REF) {
      result = std::max(result, op.Cast<duckdb::LogicalCTERef>().cte_index.index + 1);
    }
    for (auto const& child : op.children) {
      result = std::max(result, bound(*child));
    }
    return result;
  }

  idx_t next_;
};

/// Make @p edit's kept region the definition of a new CTE around @p slot, read in place of both
/// regions, and point every reference above them at the reads. Returns the dropped region.
unique_ptr<LogicalOperator> apply(unique_ptr<LogicalOperator>& slot,
                                  unique_ptr<LogicalOperator>& plan,
                                  sharing const& edit,
                                  table_index_source& indexes)
{
  auto const cte          = indexes.next();
  auto const kept_read    = indexes.next();
  auto const dropped_read = indexes.next();
  auto const projection   = indexes.next();
  auto const name         = "__sirius_shared_join_" + std::to_string(cte.index);
  duckdb::vector<duckdb::Identifier> names;
  for (std::size_t i = 0; i < edit.kept_types.size(); ++i) {
    names.emplace_back(name + "_" + std::to_string(i));
  }
  auto const read = [&](TableIndex index, idx_t estimate) {
    auto ref = duckdb::make_uniq<duckdb::LogicalCTERef>(index, cte, edit.kept_types, names);
    ref->SetEstimatedCardinality(estimate);
    return ref;
  };

  auto definition = std::move(*edit.kept);
  auto removed    = std::move(*edit.dropped);
  *edit.kept      = read(kept_read, definition->estimated_cardinality);
  duckdb::vector<unique_ptr<duckdb::Expression>> columns;
  for (std::size_t i = 0; i < edit.dropped_types.size(); ++i) {
    columns.push_back(
      flat::column(edit.dropped_types[i],
                   ColumnBinding(dropped_read, duckdb::ProjectionIndex(edit.dropped_from[i]))));
  }
  auto rebuilt = duckdb::make_uniq<duckdb::LogicalProjection>(projection, std::move(columns));
  rebuilt->children.push_back(read(dropped_read, removed->estimated_cardinality));
  rebuilt->SetEstimatedCardinality(removed->estimated_cardinality);
  *edit.dropped = std::move(rebuilt);

  auto* const definition_root  = definition.get();
  auto const consumer_estimate = slot->estimated_cardinality;
  slot                         = duckdb::make_uniq<duckdb::LogicalMaterializedCTE>(
    duckdb::Identifier(name),
    cte,
    edit.kept_types.size(),
    std::move(definition),
    std::move(slot),
    duckdb::CTEMaterialize::CTE_MATERIALIZE_ALWAYS);
  slot->SetEstimatedCardinality(consumer_estimate);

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
  return removed;
}

struct sharer {
  duckdb::ClientContext& context;
  unique_ptr<LogicalOperator>& plan;
  table_index_source indexes;
  std::vector<unique_ptr<LogicalOperator>> removed;

  /// Post-order, so that a slot is matched after everything below it. A rewritten slot is a CTE,
  /// which no region contains, so no region is shared twice.
  void visit(unique_ptr<LogicalOperator>& node)
  {
    if (node->type == LogicalOperatorType::LOGICAL_RECURSIVE_CTE) { return; }
    for (auto& child : node->children) {
      visit(child);
    }
    if (auto const edit = match(context, *node)) {
      removed.push_back(apply(node, plan, *edit, indexes));
    }
  }
};

}  // namespace

std::vector<unique_ptr<LogicalOperator>> share_equal_joins(duckdb::ClientContext& context,
                                                           unique_ptr<LogicalOperator>& plan,
                                                           idx_t reserved_table_indices)
{
  sharer pass{context, plan, table_index_source(*plan, reserved_table_indices), {}};
  pass.visit(plan);
  if (!pass.removed.empty()) {
    SIRIUS_LOG_INFO(
      "[equal join sharing] Computed {} pair(s) of equal joins once, as a materialized CTE read in "
      "both places",
      pass.removed.size());
  }
  return std::move(pass.removed);
}

}  // namespace sirius::planner
