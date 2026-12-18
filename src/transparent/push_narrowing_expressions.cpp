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

#include "transparent/push_narrowing_expressions.hpp"

#include <duckdb/common/types.hpp>
#include <duckdb/common/types/decimal.hpp>
#include <duckdb/optimizer/column_binding_replacer.hpp>
#include <duckdb/planner/column_binding_map.hpp>
#include <duckdb/planner/expression/bound_cast_expression.hpp>
#include <duckdb/planner/expression/bound_columnref_expression.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_function_expression.hpp>
#include <duckdb/planner/expression_iterator.hpp>
#include <duckdb/planner/logical_operator_visitor.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <duckdb/planner/operator/logical_projection.hpp>
#include <log/logging.hpp>

#include <algorithm>
#include <optional>
#include <vector>

namespace sirius::transparent {

namespace {

/// Whether the DECIMAL `+`, `-` or `*` @p function cannot leave its result type.
///
/// DuckDB gives a product of two 64-bit DECIMALs 18 digits and caps other results at 38, and then
/// checks each value, as Sirius's expression evaluator does (Overflow Poison): below the join the
/// check would also run on rows the join drops. Safe are a result type that holds every value of
/// the input types, and an operation DuckDB's statistics proved cannot overflow (it then binds the
/// unchecked operator, which cannot error).
bool cannot_overflow(duckdb::BoundFunctionExpression const& function, bool multiply)
{
  if (function.Function().GetErrorMode() != duckdb::FunctionErrors::CAN_THROW_RUNTIME_ERROR) {
    return true;
  }
  int integral = 0;
  int scale    = 0;
  for (auto const& child : function.GetChildren()) {
    auto const& type = child->GetReturnType();
    if (type.id() != duckdb::LogicalTypeId::DECIMAL) { return false; }
    int const child_scale    = duckdb::DecimalType::GetScale(type);
    int const child_integral = duckdb::DecimalType::GetWidth(type) - child_scale;
    integral = multiply ? integral + child_integral : std::max(integral, child_integral);
    scale    = multiply ? scale + child_scale : std::max(scale, child_scale);
  }
  // A sum or difference of two values can carry into one more digit.
  if (!multiply && function.GetChildren().size() == 2) { ++integral; }
  auto const& result        = function.GetReturnType();
  int const result_scale    = duckdb::DecimalType::GetScale(result);
  int const result_integral = duckdb::DecimalType::GetWidth(result) - result_scale;
  return result_scale >= scale && result_integral >= integral;
}

/// Whether @p expr is DECIMAL or DOUBLE `+`, `-`, `*` over columns, constants and widening DECIMAL
/// casts, and no DECIMAL operation can leave its type.
bool movable(duckdb::Expression const& expr)
{
  switch (expr.GetExpressionClass()) {
    case duckdb::ExpressionClass::BOUND_COLUMN_REF:
      return expr.Cast<duckdb::BoundColumnRefExpression>().Depth() == 0;
    case duckdb::ExpressionClass::BOUND_CONSTANT: return true;
    case duckdb::ExpressionClass::BOUND_FUNCTION: {
      auto const& function = expr.Cast<duckdb::BoundFunctionExpression>();
      if (duckdb::BoundCastExpression::IsCast(expr)) {
        auto const& child  = duckdb::BoundCastExpression::Child(function);
        auto const& source = child.GetReturnType();
        auto const& target = function.GetReturnType();
        if (duckdb::BoundCastExpression::IsTryCast(function) ||
            source.id() != duckdb::LogicalTypeId::DECIMAL ||
            target.id() != duckdb::LogicalTypeId::DECIMAL) {
          return false;
        }
        auto const source_scale = duckdb::DecimalType::GetScale(source);
        auto const target_scale = duckdb::DecimalType::GetScale(target);
        return target_scale >= source_scale &&
               duckdb::DecimalType::GetWidth(target) - target_scale >=
                 duckdb::DecimalType::GetWidth(source) - source_scale &&
               movable(child);
      }
      auto const& name  = function.Function().GetName().GetIdentifierName();
      auto const result = function.GetReturnType().id();
      if ((name != "+" && name != "-" && name != "*") ||
          (result != duckdb::LogicalTypeId::DECIMAL && result != duckdb::LogicalTypeId::DOUBLE)) {
        return false;
      }
      if (result == duckdb::LogicalTypeId::DECIMAL && !cannot_overflow(function, name == "*")) {
        return false;
      }
      return std::all_of(function.GetChildren().begin(),
                         function.GetChildren().end(),
                         [](auto const& child) { return movable(*child); });
    }
    default: return false;
  }
}

using reference_counts = duckdb::column_binding_map_t<std::size_t>;

void count_references(duckdb::Expression const& expr, reference_counts& counts)
{
  duckdb::ExpressionIterator::VisitExpression<duckdb::BoundColumnRefExpression>(
    expr, [&](auto const& column) { ++counts[column.Binding()]; });
}

// Moving arithmetic below a selective join can multiply the work even when it saves bytes.
// Limit that increase to under five times the estimated evaluations above the join. A share of
// exactly 20% is DuckDB's default filter selectivity, an estimate no statistics back, so it is
// treated as selective.
bool too_selective(duckdb::LogicalOperator const& join, duckdb::LogicalOperator const& input)
{
  constexpr double min_kept_share = 0.20;
  return join.has_estimated_cardinality && input.has_estimated_cardinality &&
         static_cast<double>(join.estimated_cardinality) <=
           min_kept_share * static_cast<double>(input.estimated_cardinality);
}

std::size_t width_of(duckdb::LogicalType const& type)
{
  auto const physical = type.InternalType();
  // A variable-size column counts as wide: dropping one always narrows the row.
  return duckdb::TypeIsConstantSize(physical) ? duckdb::GetTypeIdSize(physical) : 16;
}

std::size_t push_below(duckdb::LogicalProjection& projection, duckdb::Binder& binder)
{
  if (projection.children.size() != 1 ||
      projection.children[0]->type != duckdb::LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
    return 0;
  }
  auto& join = projection.children[0]->Cast<duckdb::LogicalComparisonJoin>();
  if (join.join_type != duckdb::JoinType::INNER) { return 0; }

  // Count uses once, including references in join conditions. Repeated uses within a
  // single expression are fine, but any other consumer needs the original column.
  reference_counts uses;
  duckdb::LogicalOperatorVisitor::EnumerateExpressions(
    join, [&](auto const* expr) { count_references(**expr, uses); });
  std::vector<reference_counts> inputs(projection.expressions.size());
  for (std::size_t k = 0; k < projection.expressions.size(); ++k) {
    count_references(*projection.expressions[k], inputs[k]);
    for (auto const& [binding, count] : inputs[k]) {
      uses[binding] += count;
    }
  }

  std::size_t moved = 0;
  for (std::size_t side = 0; side < 2; ++side) {
    auto& child = join.children[side];
    if (too_selective(join, *child)) { continue; }
    auto const bindings = child->GetColumnBindings();
    child->ResolveOperatorTypes();
    auto const& types = child->types;
    duckdb::column_binding_map_t<std::size_t> positions;
    for (std::size_t i = 0; i < bindings.size(); ++i) {
      positions.emplace(bindings[i], i);
    }

    // The child columns that stop being needed, and the projection's expressions that move.
    std::vector<bool> dropped(bindings.size(), false);
    std::vector<std::size_t> moving;
    for (std::size_t k = 0; k < projection.expressions.size(); ++k) {
      auto& expr = projection.expressions[k];
      if (expr->GetExpressionClass() == duckdb::ExpressionClass::BOUND_COLUMN_REF ||
          expr->IsVolatile() || !movable(*expr)) {
        continue;
      }
      if (inputs[k].empty()) { continue; }
      std::size_t input_width = 0;
      bool only_here          = true;
      for (auto const& [binding, count] : inputs[k]) {
        auto const pos = positions.find(binding);
        if (pos == positions.end() || uses.at(binding) != count) {
          only_here = false;
          break;
        }
        input_width += width_of(types[pos->second]);
      }
      if (!only_here || width_of(expr->GetReturnType()) >= input_width) { continue; }
      for (auto const& input : inputs[k]) {
        dropped[positions.at(input.first)] = true;
      }
      moving.push_back(k);
    }
    if (moving.empty()) { continue; }

    auto const table_index = binder.GenerateTableIndex();
    duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> select_list;
    duckdb::ColumnBindingReplacer replacer;
    std::vector<std::optional<std::size_t>> kept_at(bindings.size());
    for (std::size_t i = 0; i < bindings.size(); ++i) {
      if (dropped[i]) { continue; }
      kept_at[i] = select_list.size();
      replacer.replacement_bindings.emplace_back(
        bindings[i],
        duckdb::ColumnBinding(table_index, duckdb::ProjectionIndex(select_list.size())));
      select_list.push_back(
        duckdb::make_uniq<duckdb::BoundColumnRefExpression>(types[i], bindings[i]));
    }
    auto& map = side == 0 ? join.left_projection_map : join.right_projection_map;
    duckdb::vector<duckdb::ProjectionIndex> new_map;
    for (auto const& visible : map) {
      if (auto const kept = kept_at[static_cast<duckdb::idx_t>(visible)]) {
        new_map.emplace_back(*kept);
      }
    }
    for (auto const k : moving) {
      auto& expr       = projection.expressions[k];
      auto const alias = expr->GetAlias();
      auto const type  = expr->GetReturnType();
      duckdb::ColumnBinding const output(table_index, duckdb::ProjectionIndex(select_list.size()));
      if (!map.empty()) { new_map.emplace_back(select_list.size()); }
      select_list.push_back(std::move(expr));
      expr = duckdb::make_uniq<duckdb::BoundColumnRefExpression>(type, output);
      expr->SetAlias(alias);
    }
    if (!map.empty()) { map = std::move(new_map); }

    auto lower = duckdb::make_uniq<duckdb::LogicalProjection>(table_index, std::move(select_list));
    if (child->has_estimated_cardinality) {
      lower->SetEstimatedCardinality(child->estimated_cardinality);
    }
    lower->children.push_back(std::move(child));
    child = std::move(lower);

    // The projection redefines every binding, so nothing above it references the child's.
    replacer.BuildIndex();
    replacer.VisitOperatorBindings(join);
    replacer.VisitOperatorBindings(projection);
    moved += moving.size();
  }
  if (moved > 0) { projection.ResolveOperatorTypes(); }
  return moved;
}

}  // namespace

std::size_t push_narrowing_expressions(duckdb::LogicalOperator& plan, duckdb::Binder& binder)
{
  std::size_t moved = 0;
  for (auto& child : plan.children) {
    moved += push_narrowing_expressions(*child, binder);
  }
  if (plan.type == duckdb::LogicalOperatorType::LOGICAL_PROJECTION) {
    auto const here = push_below(plan.Cast<duckdb::LogicalProjection>(), binder);
    if (here > 0) {
      SIRIUS_LOG_INFO("Moved {} projection expression(s) below an inner join", here);
    }
    moved += here;
  }
  return moved;
}

}  // namespace sirius::transparent
