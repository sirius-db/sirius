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
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_materialized_cte.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "log/logging.hpp"
#include "planner/sirius_plan_flat_tree.hpp"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <numeric>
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

/// A subtree that a CTE read replaces.
struct dropped_subtree {
  unique_ptr<LogicalOperator>* owner;
  duckdb::vector<ColumnBinding> bindings;
  duckdb::vector<duckdb::LogicalType> types;
  std::vector<idx_t> from;  ///< Output `i` is kept output `from[i]`
  /// Each scan of the kept subtree with the scan of this one that reads the same rows
  std::vector<std::pair<duckdb::LogicalGet*, duckdb::LogicalGet const*>> paired_scans;
};

/// The whole edit, computed before anything changes.
struct sharing {
  unique_ptr<LogicalOperator>* kept;  ///< Owner of the subtree that becomes the CTE definition
  duckdb::vector<ColumnBinding> kept_bindings;
  duckdb::vector<duckdb::LogicalType> kept_types;
  std::vector<dropped_subtree> dropped;
};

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

/// The scans of @p kept and @p dropped that read the same rows.
std::vector<std::pair<duckdb::LogicalGet*, duckdb::LogicalGet const*>> pair_scans(
  flat::flat_tree const& kept, flat::flat_tree const& dropped, std::span<std::size_t const> leaf_of)
{
  std::vector<std::pair<duckdb::LogicalGet*, duckdb::LogicalGet const*>> pairs;
  pairs.reserve(dropped.leaves.size());
  for (std::size_t i = 0; i < dropped.leaves.size(); ++i) {
    pairs.emplace_back(&kept.leaves[leaf_of[i]].op->Cast<duckdb::LogicalGet>(),
                       &dropped.leaves[i].op->Cast<duckdb::LogicalGet>());
  }
  return pairs;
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
  sharing edit{kept.owner, kept_root.GetColumnBindings(), {}, {}};
  dropped_subtree removed{dropped.owner, dropped_root.GetColumnBindings(), {}, {}, {}};
  if (edit.kept_bindings.empty() || removed.bindings.empty()) { return std::nullopt; }
  removed.paired_scans = pair_scans(kept.tree, dropped.tree, leaf_of);
  std::vector<duckdb::Expression const*> kept_values;
  kept_values.reserve(edit.kept_bindings.size());
  edit.kept_types.reserve(edit.kept_bindings.size());
  for (auto const& binding : edit.kept_bindings) {
    auto const value = kept.tree.columns.find(binding);
    if (value == kept.tree.columns.end()) { return std::nullopt; }
    kept_values.push_back(value->second.get());
    edit.kept_types.push_back(value->second->GetReturnType());
  }
  removed.types.reserve(removed.bindings.size());
  removed.from.reserve(removed.bindings.size());
  for (auto const& binding : removed.bindings) {
    auto const value = dropped.tree.columns.find(binding);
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
    removed.types.push_back(dropped_type);
    removed.from.push_back(*source);
  }
  edit.dropped.push_back(std::move(removed));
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

/// Make @p edit's kept subtree the definition of a new CTE around @p slot, read in place of it and
/// of the dropped ones, and point every reference above them at the reads.
void apply(unique_ptr<LogicalOperator>& slot,
           unique_ptr<LogicalOperator>& plan,
           sharing const& edit,
           std::string const& prefix,
           duckdb::Binder& binder)
{
  auto const cte       = binder.GenerateTableIndex();
  auto const kept_read = binder.GenerateTableIndex();
  auto const name      = prefix + std::to_string(cte.index);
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

  // Every target binding is new, so no replacement can feed another.
  duckdb::ColumnBindingReplacer replacer;
  auto definition = std::move(*edit.kept);
  *edit.kept      = read(kept_read, definition->estimated_cardinality);
  for (std::size_t j = 0; j < edit.kept_bindings.size(); ++j) {
    replacer.replacement_bindings.emplace_back(
      edit.kept_bindings[j], ColumnBinding(kept_read, duckdb::ProjectionIndex(j)));
  }
  for (auto const& dropped : edit.dropped) {
    auto const dropped_read = binder.GenerateTableIndex();
    auto const projection   = binder.GenerateTableIndex();
    auto const removed      = std::move(*dropped.owner);
    for (auto const& [kept_scan, dropped_scan] : dropped.paired_scans) {
      flat::intersect_optional_filters(*kept_scan, *dropped_scan);
    }
    auto const estimate = removed->has_estimated_cardinality ? removed->estimated_cardinality
                                                             : definition->estimated_cardinality;
    duckdb::vector<unique_ptr<duckdb::Expression>> columns;
    for (std::size_t i = 0; i < dropped.types.size(); ++i) {
      columns.push_back(flat::column(
        dropped.types[i], ColumnBinding(dropped_read, duckdb::ProjectionIndex(dropped.from[i]))));
      replacer.replacement_bindings.emplace_back(
        dropped.bindings[i], ColumnBinding(projection, duckdb::ProjectionIndex(i)));
    }
    auto rebuilt   = duckdb::make_uniq<duckdb::LogicalProjection>(projection, std::move(columns));
    rebuilt->types = dropped.types;
    rebuilt->children.push_back(read(dropped_read, estimate));
    rebuilt->SetEstimatedCardinality(estimate);
    *dropped.owner = std::move(rebuilt);
  }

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

  replacer.stop_operator = definition_root;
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
      apply(node, plan, *edit, "__sirius_shared_join_", binder);
      ++shared;
    }
  }
};

/// An aggregate over scans, with what it groups by and computes over their columns.
struct aggregate_candidate {
  /// The owners of the operators from the plan's root down to the aggregate
  std::vector<unique_ptr<LogicalOperator>*> path;
  flat::flat_tree input;
  /// The groups, then the aggregates: the operator's output columns
  std::vector<unique_ptr<duckdb::Expression>> outputs;
  std::size_t groups;
  double share;  ///< The part of its rows that the joins above it are estimated to need

  duckdb::LogicalAggregate& aggregate() const
  {
    return (*path.back())->Cast<duckdb::LogicalAggregate>();
  }
};

/// The estimated part of the rows of the operator at the end of @p path that the joins above it
/// keep. Sirius pushes a hash join's keys as a runtime filter into the scan on its other side,
/// through projections, filters, joins and aggregates, but not through a CTE read.
double needed_share(std::span<unique_ptr<LogicalOperator>* const> path)
{
  double share = 1;
  for (std::size_t i = path.size() - 1; i > 0; --i) {
    auto const& below = **path[i];
    auto const& above = **path[i - 1];
    if (above.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
      auto const& conditions = above.Cast<duckdb::LogicalComparisonJoin>().conditions;
      bool const has_key     = std::ranges::any_of(conditions, [](auto const& condition) {
        return condition.IsComparison() &&
               condition.GetComparisonType() == duckdb::ExpressionType::COMPARE_EQUAL;
      });
      if (has_key && above.has_estimated_cardinality && below.has_estimated_cardinality &&
          above.estimated_cardinality < below.estimated_cardinality) {
        share *= static_cast<double>(above.estimated_cardinality) /
                 static_cast<double>(below.estimated_cardinality);
      }
    } else if (above.type != LogicalOperatorType::LOGICAL_PROJECTION &&
               above.type != LogicalOperatorType::LOGICAL_FILTER &&
               above.type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
      break;
    }
  }
  return share;
}

/// The aggregate that owns the end of @p path, when `region_at`'s conditions hold for its input and
/// it groups by all its groups at once.
std::optional<aggregate_candidate> candidate_at(std::vector<unique_ptr<LogicalOperator>*> path)
{
  auto const& aggregate = (*path.back())->Cast<duckdb::LogicalAggregate>();
  auto const& sets      = aggregate.grouping_sets;
  if (!aggregate.grouping_functions.empty() || sets.size() > 1 ||
      (sets.size() == 1 && sets[0].size() != aggregate.groups.size())) {
    return std::nullopt;
  }
  auto const share = needed_share(path);
  aggregate_candidate found{std::move(path), {}, {}, aggregate.groups.size(), share};
  if (!flat::flatten(*aggregate.children[0], found.input, nullptr) ||
      !std::ranges::all_of(
        found.input.leaves,
        [](flat::leaf const& leaf) { return leaf.kind == flat::leaf_kind::scan; }) ||
      flat::can_throw(found.input)) {
    return std::nullopt;
  }
  for (auto const* const list : {&aggregate.groups, &aggregate.expressions}) {
    for (auto const& expression : *list) {
      auto value = flat::resolve(*expression, found.input);
      if (!value) { return std::nullopt; }
      found.outputs.push_back(std::move(value));
    }
  }
  return found;
}

/// The aggregates of @p node and below. What a recursive CTE or the right side of a delim join
/// holds may run more than once, and a positional join pairs rows by their order. Below a UNION, a
/// hash join whose probe side is a CTE read can miss its last tasks and hang.
void collect_aggregates(unique_ptr<LogicalOperator>& node,
                        std::vector<unique_ptr<LogicalOperator>*>& path,
                        std::vector<aggregate_candidate>& found)
{
  if (node->type == LogicalOperatorType::LOGICAL_RECURSIVE_CTE ||
      node->type == LogicalOperatorType::LOGICAL_DELIM_JOIN ||
      node->type == LogicalOperatorType::LOGICAL_POSITIONAL_JOIN ||
      node->type == LogicalOperatorType::LOGICAL_UNION) {
    return;
  }
  path.push_back(&node);
  if (node->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
    if (auto candidate = candidate_at(path)) { found.push_back(std::move(*candidate)); }
  }
  for (auto& child : node->children) {
    collect_aggregates(child, path, found);
  }
  path.pop_back();
}

/// @p dropped as a read of @p kept, when both group the same rows by the same values and @p kept
/// computes every aggregate of @p dropped.
std::optional<dropped_subtree> match(duckdb::ClientContext& context,
                                     aggregate_candidate const& kept,
                                     aggregate_candidate const& dropped)
{
  if (kept.groups != dropped.groups || kept.outputs.size() < dropped.outputs.size() ||
      kept.input.leaves.size() != dropped.input.leaves.size()) {
    return std::nullopt;
  }
  auto const leaf_of = flat::same_relation(context, kept.input, dropped.input);
  if (!leaf_of) { return std::nullopt; }
  dropped_subtree read{dropped.path.back(), dropped.aggregate().GetColumnBindings(), {}, {}, {}};
  std::vector<bool> used(kept.groups, false);
  for (std::size_t i = 0; i < dropped.outputs.size(); ++i) {
    auto const wanted = flat::remap_leaves(*dropped.outputs[i], *leaf_of);
    // A group reads a group, and an aggregate reads an aggregate.
    auto const first = i < dropped.groups ? 0 : kept.groups;
    auto const last  = i < dropped.groups ? kept.groups : kept.outputs.size();
    auto j           = first;
    while (j < last && !((j >= kept.groups || !used[j]) &&
                         kept.outputs[j]->GetReturnType() == wanted->GetReturnType() &&
                         flat::same_expression(*kept.outputs[j], *wanted))) {
      ++j;
    }
    if (j == last) { return std::nullopt; }
    if (j < kept.groups) { used[j] = true; }
    read.from.push_back(j);
    read.types.push_back(wanted->GetReturnType());
  }
  read.paired_scans = pair_scans(kept.input, dropped.input, *leaf_of);
  return read;
}

/// The owner of the lowest operator above all of @p group, when a CTE around it can feed them.
unique_ptr<LogicalOperator>* slot_above(std::span<aggregate_candidate const* const> group)
{
  std::size_t depth = 0;
  while (std::ranges::all_of(group, [&](auto const* one) {
    return depth < one->path.size() && one->path[depth] == group[0]->path[depth];
  })) {
    ++depth;
  }
  // No aggregate is above another one: its input would not be scans alone.
  auto* const slot = group[0]->path[depth - 1];
  if (!can_hold_cte(**slot)) { return nullptr; }
  for (auto const* const one : group) {
    for (auto const* const owner : std::span{one->path}.subspan(depth)) {
      if ((*owner)->type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE) { return nullptr; }
    }
  }
  return slot;
}

/// The least that the readers of one aggregate need together, as a multiple of its rows. The shared
/// scan reads them all once, so readers that need few rows are better off with scans of their own.
constexpr double min_needed_share = 1.5;

/// Share the first group of equal aggregates found, and return how many aggregates that removed.
std::size_t share_one_group(duckdb::ClientContext& context,
                            duckdb::Binder& binder,
                            unique_ptr<LogicalOperator>& plan)
{
  std::vector<unique_ptr<LogicalOperator>*> path;
  std::vector<aggregate_candidate> candidates;
  collect_aggregates(plan, path, candidates);
  // The definition computes the most.
  std::ranges::stable_sort(
    candidates, std::greater{}, [](auto const& candidate) { return candidate.outputs.size(); });
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    auto const& kept = candidates[i];
    sharing edit{kept.path.back(), kept.aggregate().GetColumnBindings(), {}, {}};
    std::vector<aggregate_candidate const*> group{&kept};
    auto* slot = static_cast<unique_ptr<LogicalOperator>*>(nullptr);
    for (std::size_t j = i + 1; j < candidates.size(); ++j) {
      auto read = match(context, kept, candidates[j]);
      if (!read) { continue; }
      group.push_back(&candidates[j]);
      if (auto* const wider = slot_above(group)) {
        slot = wider;
        edit.dropped.push_back(std::move(*read));
      } else {
        group.pop_back();
      }
    }
    auto const needed =
      std::accumulate(group.begin(), group.end(), 0.0, [](double sum, auto const* one) {
        return sum + one->share;
      });
    if (!slot || needed < min_needed_share) { continue; }
    for (auto const& output : kept.outputs) {
      edit.kept_types.push_back(output->GetReturnType());
    }
    apply(*slot, plan, edit, "__sirius_shared_aggregate_", binder);
    return edit.dropped.size();
  }
  return 0;
}

}  // namespace

std::size_t share_equal_aggregates(duckdb::ClientContext& context,
                                   duckdb::Binder& binder,
                                   unique_ptr<LogicalOperator>& plan)
{
  std::size_t shared = 0;
  // An edit moves the operators that the other candidates point to, so search again after each.
  while (auto const removed = share_one_group(context, binder, plan)) {
    shared += removed;
  }
  if (shared > 0) {
    SIRIUS_LOG_INFO(
      "[equal aggregate sharing] Computed {} aggregate(s) once with an equal one, as a "
      "materialized CTE read in each place",
      shared);
  }
  return shared;
}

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
