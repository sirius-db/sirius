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

#include "planner/ungrouped_distinct_split.hpp"

#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "expression/aggregate_id.hpp"
#include "expression/function_id.hpp"
#include "helper/type_conversions.hpp"
#include "planner/aggregate_binding.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace sirius::planner {

namespace {

using duckdb::BoundAggregateExpression;
using duckdb::Expression;
using duckdb::LogicalType;

std::unique_ptr<sirius::ast::node> cast_to(std::unique_ptr<sirius::ast::node> value,
                                           sirius::logical_type type)
{
  return std::make_unique<sirius::ast::node>(sirius::ast::cast{std::move(value), std::move(type)});
}

/// The expression every COUNT(DISTINCT) of @p op counts, or null when @p op has none, has two
/// different ones, or cannot be split.
Expression const* distinct_expression(duckdb::LogicalAggregate const& op)
{
  Expression const* distinct = nullptr;
  for (auto const& expression : op.expressions) {
    auto const& aggregate = expression->Cast<BoundAggregateExpression>();
    auto const& arguments = aggregate.GetChildren();
    if (aggregate.GetOrderBys() || arguments.size() > 1 ||
        aggregate.StateExportMode() != duckdb::AggregateStateExportMode::NONE) {
      return nullptr;
    }
    if (aggregate.IsDistinct()) {
      if (aggregate.GetFilter() || arguments.empty() ||
          (distinct && !distinct->Equals(*arguments[0]))) {
        return nullptr;
      }
      distinct = arguments[0].get();
      continue;
    }
    switch (sirius::from_duckdb_aggregate_name(aggregate.Function().GetName().GetIdentifierName())
              .value_or(sirius::aggregate_id::first)) {
      case sirius::aggregate_id::count:
      case sirius::aggregate_id::count_star:
      case sirius::aggregate_id::min:
      case sirius::aggregate_id::max: break;
      case sirius::aggregate_id::avg:
        if (aggregate.GetReturnType() != LogicalType::DOUBLE) { return nullptr; }
        [[fallthrough]];
      case sirius::aggregate_id::sum:
      case sirius::aggregate_id::sum_no_overflow:
        if (sum_blocker(arguments[0]->GetReturnType(), sum_grouping::MULTIPLE_KEYS_PER_GROUP)) {
          return nullptr;
        }
        break;
      default: return nullptr;
    }
  }
  return distinct;
}

}  // namespace

std::optional<ungrouped_distinct_split> split_ungrouped_distinct(duckdb::ClientContext& context,
                                                                 duckdb::LogicalAggregate& op)
{
  if (!op.groups.empty()) { return std::nullopt; }
  auto const* distinct = distinct_expression(op);
  if (!distinct) { return std::nullopt; }

  // Column 0 of the grouped aggregate is the distinct value, and its aggregates follow.
  duckdb::vector<duckdb::unique_ptr<Expression>> grouped;
  duckdb::vector<duckdb::unique_ptr<Expression>> total;
  // Each adds an aggregate over the groups and returns a reference to its result.
  auto const combine = [&](char const* name, LogicalType const& type, std::size_t column) {
    total.push_back(bind_builtin_aggregate(
      context, name, type, duckdb::make_uniq<duckdb::BoundReferenceExpression>(type, column)));
    return std::make_unique<sirius::ast::node>(
      sirius::ast::reference{static_cast<std::uint32_t>(total.size() - 1),
                             sirius::from_duckdb(total.back()->GetReturnType())});
  };
  auto const combine_partial = [&](char const* name, duckdb::unique_ptr<Expression> partial) {
    grouped.push_back(std::move(partial));
    return combine(name, grouped.back()->GetReturnType(), grouped.size());
  };
  auto const bigint      = sirius::from_duckdb(LogicalType::BIGINT);
  auto const float64     = sirius::from_duckdb(LogicalType::DOUBLE);
  auto const total_count = [&](duckdb::unique_ptr<Expression> count) {
    // Without a group the SUM is NULL, and a COUNT is 0.
    std::vector<std::unique_ptr<sirius::ast::node>> alternatives;
    alternatives.push_back(cast_to(combine_partial("sum", std::move(count)), bigint));
    alternatives.push_back(std::make_unique<sirius::ast::node>(
      sirius::ast::constant{sirius::value{std::int64_t{0}}, bigint}));
    return std::make_unique<sirius::ast::node>(
      sirius::ast::coalesce{std::move(alternatives), bigint});
  };

  ungrouped_distinct_split split;
  for (auto const& expression : op.expressions) {
    auto const& aggregate = expression->Cast<BoundAggregateExpression>();
    if (aggregate.IsDistinct()) {
      split.outputs.push_back(combine("count", distinct->GetReturnType(), 0));
      continue;
    }
    switch (
      *sirius::from_duckdb_aggregate_name(aggregate.Function().GetName().GetIdentifierName())) {
      case sirius::aggregate_id::count:
      case sirius::aggregate_id::count_star:
        split.outputs.push_back(total_count(aggregate.Copy()));
        break;
      case sirius::aggregate_id::min:
        split.outputs.push_back(combine_partial("min", aggregate.Copy()));
        break;
      case sirius::aggregate_id::max:
        split.outputs.push_back(combine_partial("max", aggregate.Copy()));
        break;
      case sirius::aggregate_id::avg: {
        auto const& argument = *aggregate.GetChildren()[0];
        auto const partial   = [&](char const* name) {
          return bind_builtin_aggregate(
            context,
            name,
            argument.GetReturnType(),
            argument.Copy(),
            aggregate.GetFilter() ? aggregate.GetFilter()->Copy() : nullptr);
        };
        std::vector<std::unique_ptr<sirius::ast::node>> operands;
        operands.push_back(cast_to(combine_partial("sum", partial("sum")), float64));
        operands.push_back(cast_to(combine_partial("sum", partial("count")), float64));
        split.outputs.push_back(std::make_unique<sirius::ast::node>(
          sirius::ast::function_call{sirius::function_id::div, std::move(operands), float64}));
        break;
      }
      default: split.outputs.push_back(combine_partial("sum", aggregate.Copy())); break;
    }
  }

  // Column references are resolved, so no operator above reads these table indexes.
  duckdb::TableIndex const unused{0};
  auto by_value = duckdb::make_uniq<duckdb::LogicalAggregate>(unused, unused, std::move(grouped));
  by_value->groups.push_back(distinct->Copy());
  by_value->children.push_back(std::move(op.children[0]));
  split.aggregate = duckdb::make_uniq<duckdb::LogicalAggregate>(unused, unused, std::move(total));
  split.aggregate->children.push_back(std::move(by_value));
  split.aggregate->ResolveOperatorTypes();
  return split;
}

}  // namespace sirius::planner
