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

#include "planner/build_side_choice.hpp"

#include "planner/dynamic_filter/build_filter_evidence.hpp"

#include <duckdb/common/enums/expression_type.hpp>
#include <duckdb/common/enums/join_type.hpp>
#include <duckdb/planner/expression_iterator.hpp>
#include <duckdb/planner/logical_operator_visitor.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <duckdb/planner/operator/logical_filter.hpp>
#include <duckdb/planner/operator/logical_order.hpp>
#include <log/logging.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace sirius::planner {

namespace {

bool swappable(duckdb::LogicalComparisonJoin const& join)
{
  return join.join_type == duckdb::JoinType::INNER && join.duplicate_eliminated_columns.empty() &&
         std::all_of(join.conditions.begin(),
                     join.conditions.end(),
                     [](auto const& condition) { return condition.IsComparison(); }) &&
         std::any_of(join.conditions.begin(), join.conditions.end(), [](auto const& condition) {
           return condition.GetComparisonType() == duckdb::ExpressionType::COMPARE_EQUAL;
         });
}

/// DuckDB's BuildProbeSideOptimizer::FlipChildren for an inner comparison join.
void flip(duckdb::LogicalComparisonJoin& join)
{
  std::swap(join.children[0], join.children[1]);
  for (auto& condition : join.conditions) {
    condition =
      duckdb::JoinCondition(condition.RightReference()->Copy(),
                            condition.LeftReference()->Copy(),
                            duckdb::FlipComparisonExpression(condition.GetComparisonType()));
  }
  std::swap(join.left_projection_map, join.right_projection_map);
}

/// A projection map of an operator: positions in the output of one of its children.
struct projection_map {
  duckdb::vector<duckdb::ProjectionIndex>* positions;
  std::size_t child;
  /// The columns it takes, read while the positions are right.
  duckdb::vector<duckdb::ColumnBinding> taken;
};

/// The non-empty projection maps of @p op.
std::vector<projection_map> projection_maps(duckdb::LogicalOperator& op)
{
  std::vector<projection_map> maps;
  auto const add = [&](duckdb::vector<duckdb::ProjectionIndex>& positions, std::size_t child) {
    if (positions.empty()) { return; }
    maps.push_back(
      {&positions,
       child,
       duckdb::LogicalOperator::MapBindings(op.children[child]->GetColumnBindings(), positions)});
  };
  if (auto* join = dynamic_cast<duckdb::LogicalJoin*>(&op)) {
    add(join->left_projection_map, 0);
    add(join->right_projection_map, 1);
  } else if (op.type == duckdb::LogicalOperatorType::LOGICAL_FILTER) {
    add(op.Cast<duckdb::LogicalFilter>().projection_map, 0);
  } else if (op.type == duckdb::LogicalOperatorType::LOGICAL_ORDER_BY) {
    add(op.Cast<duckdb::LogicalOrder>().projection_map, 0);
  }
  return maps;
}

/// Points each of @p maps of @p op at the columns it took, in its child's reordered output.
void remap(duckdb::LogicalOperator& op, std::vector<projection_map> const& maps)
{
  for (auto const& map : maps) {
    auto const bindings = op.children[map.child]->GetColumnBindings();
    for (std::size_t i = 0; i < map.taken.size(); ++i) {
      auto const at = std::find(bindings.begin(), bindings.end(), map.taken[i]);
      (*map.positions)[i] =
        duckdb::ProjectionIndex(static_cast<duckdb::idx_t>(at - bindings.begin()));
    }
  }
}

/// A fragment can supply an already resolved plan. A second binding pass leaves a positional
/// reference untouched, even inside an aggregate or a predicate.
bool reads_by_position(duckdb::LogicalOperator const& op)
{
  bool positional = false;
  duckdb::LogicalOperatorVisitor::EnumerateExpressions(
    op, [&](duckdb::unique_ptr<duckdb::Expression> const* expression) {
      duckdb::ExpressionIterator::VisitExpressionClass(
        **expression, duckdb::ExpressionClass::BOUND_REF, [&](auto const&) { positional = true; });
    });
  return positional;
}

/// Whether the output of child @p child of @p op must keep its column order, when @p op's must
/// (@p keeps): a join that swaps its sides puts its right side's columns first.
bool child_keeps_order(duckdb::LogicalOperator const& op,
                       std::size_t child,
                       std::vector<projection_map> const& maps,
                       bool keeps)
{
  switch (op.type) {
    case duckdb::LogicalOperatorType::LOGICAL_PROJECTION:
    case duckdb::LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY:
      // They read their child's columns by binding.
      return false;
    case duckdb::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
      // A CTE read takes the definition's columns by position. Sirius's equal-join sharing makes
      // CTEs whose definition is a join.
      return child == 0 || keeps;
    case duckdb::LogicalOperatorType::LOGICAL_RECURSIVE_CTE:
    case duckdb::LogicalOperatorType::LOGICAL_UNION:
    case duckdb::LogicalOperatorType::LOGICAL_EXCEPT:
    case duckdb::LogicalOperatorType::LOGICAL_INTERSECT: return true;
    default: break;
  }
  // remap() points a projection map at its columns' new positions.
  return keeps && std::none_of(maps.begin(), maps.end(), [&](projection_map const& map) {
           return map.child == child;
         });
}

/// The bytes of one row @p op returns. A variable-size column counts as 16 bytes, the rule of
/// push_narrowing_expressions.
std::uint64_t row_bytes(duckdb::LogicalOperator& op)
{
  op.ResolveOperatorTypes();
  std::uint64_t bytes = 0;
  for (auto const& type : op.types) {
    auto const physical = type.InternalType();
    bytes += duckdb::TypeIsConstantSize(physical) ? duckdb::GetTypeIdSize(physical) : 16;
  }
  return bytes;
}

/// Whether @p rows rows of @p width bytes each are at least @p bytes, without overflow.
bool at_least(std::uint64_t rows, std::uint64_t width, std::uint64_t bytes)
{
  if (width == 0) { return bytes == 0; }
  return rows >= bytes / width + (bytes % width == 0 ? 0 : 1);
}

struct build_choices {
  std::uint64_t next_join = 0;
  std::vector<std::uint64_t> swapped;
};

/// swap_unfiltered_builds on @p plan, whose output keeps its column order if @p keeps_order.
void swap_below(duckdb::ClientContext& context,
                duckdb::LogicalOperator& plan,
                std::uint64_t min_build_bytes,
                bool keeps_order,
                build_choices& choices)
{
  // DuckDB's own swap runs before its last column lifetime pass, which rebuilds the projection
  // maps. This one runs after it: a swap below reorders the output of a child of @p plan, in which
  // @p plan's projection maps hold positions.
  auto const maps       = projection_maps(plan);
  auto const positional = reads_by_position(plan);
  auto const before     = choices.swapped.size();
  for (std::size_t i = 0; i < plan.children.size(); ++i) {
    swap_below(context,
               *plan.children[i],
               min_build_bytes,
               positional || child_keeps_order(plan, i, maps, keeps_order),
               choices);
  }
  if (choices.swapped.size() != before) { remap(plan, maps); }
  if (plan.type != duckdb::LogicalOperatorType::LOGICAL_COMPARISON_JOIN) { return; }
  // Number every comparison join before checking its eligibility or this worker's threshold.
  auto const position = choices.next_join++;
  auto& join          = plan.Cast<duckdb::LogicalComparisonJoin>();
  if (keeps_order || !swappable(join)) { return; }
  auto& probe = *plan.children[0];
  auto& build = *plan.children[1];
  if (build_subtree_is_filtering(build) || build_relation_is_opaque(build) ||
      !build_subtree_is_filtering(probe)) {
    return;
  }
  auto const build_rows  = build.EstimateCardinality(context);
  auto const build_width = row_bytes(build);
  auto const swap        = at_least(build_rows, build_width, min_build_bytes);
  SIRIUS_LOG_INFO(
    "[build_side_choice] inner join with an unfiltered build of {} estimated rows of {} bytes and "
    "a filtered probe, swapped from {} bytes of build: {}.",
    build_rows,
    build_width,
    min_build_bytes,
    swap ? "swapped" : "kept");
  if (swap) {
    flip(join);
    choices.swapped.push_back(position);
  }
}

}  // namespace

std::vector<std::uint64_t> swap_unfiltered_builds(duckdb::ClientContext& context,
                                                  duckdb::LogicalOperator& plan,
                                                  std::uint64_t min_build_bytes)
{
  // The plan's output is the query's result, whose columns are in order.
  build_choices choices;
  swap_below(context, plan, min_build_bytes, true, choices);
  return std::move(choices.swapped);
}

}  // namespace sirius::planner
