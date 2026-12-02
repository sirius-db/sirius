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

#include "planner/aggregate_binding.hpp"

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/aggregate_function_catalog_entry.hpp"
#include "duckdb/function/function_binder.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"

#include <algorithm>
#include <utility>

namespace sirius::planner {

namespace {

duckdb::shared_ptr<duckdb::AggregateFunction const> builtin_aggregate(
  duckdb::ClientContext& context,
  char const* name,
  duckdb::vector<duckdb::LogicalType> const& types)
{
  auto& catalog = duckdb::Catalog::GetSystemCatalog(context);
  auto& entry   = catalog.GetEntry<duckdb::AggregateFunctionCatalogEntry>(
    context, duckdb::QualifiedName(catalog.GetName(), DEFAULT_SCHEMA, name));
  return entry.functions.GetFunctionByArguments(context, types);
}

bool is_arithmetic(duckdb::BoundFunctionExpression const& function)
{
  auto const& name = function.Function().GetName().GetIdentifierName();
  return name == "+" || name == "-" || name == "*" || name == "add" || name == "subtract" ||
         name == "multiply";
}

}  // namespace

duckdb::unique_ptr<duckdb::BoundAggregateExpression> bind_builtin_aggregate(
  duckdb::ClientContext& context,
  char const* name,
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> arguments)
{
  duckdb::vector<duckdb::LogicalType> types;
  types.reserve(arguments.size());
  for (auto const& argument : arguments) {
    types.push_back(argument->GetReturnType());
  }
  duckdb::FunctionBinder binder(context);
  return binder.BindAggregateFunction(builtin_aggregate(context, name, types),
                                      std::move(arguments));
}

duckdb::unique_ptr<duckdb::BoundAggregateExpression> bind_builtin_aggregate(
  duckdb::ClientContext& context,
  char const* name,
  duckdb::LogicalType const& type,
  duckdb::unique_ptr<duckdb::Expression> argument,
  duckdb::unique_ptr<duckdb::Expression> filter)
{
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> children;
  children.push_back(std::move(argument));
  duckdb::FunctionBinder binder(context);
  return binder.BindAggregateFunction(
    builtin_aggregate(context, name, {type}), std::move(children), std::move(filter));
}

char const* sum_blocker(duckdb::LogicalType const& argument, sum_grouping grouping)
{
  switch (argument.id()) {
    case duckdb::LogicalTypeId::DECIMAL:
      return argument.InternalType() == duckdb::PhysicalType::INT128 ? "sum:decimal128" : nullptr;
    case duckdb::LogicalTypeId::TINYINT:
    case duckdb::LogicalTypeId::SMALLINT:
    case duckdb::LogicalTypeId::INTEGER:
    case duckdb::LogicalTypeId::BIGINT: return nullptr;
    case duckdb::LogicalTypeId::FLOAT:
    case duckdb::LogicalTypeId::DOUBLE:
      return grouping == sum_grouping::SINGLE_KEY_PER_GROUP ? nullptr : "sum:floating";
    case duckdb::LogicalTypeId::HUGEINT: return "sum:hugeint";
    default: return "sum:other";
  }
}

bool fails_only_through_arithmetic(duckdb::Expression const& expression)
{
  if (!expression.CanThrow()) { return true; }
  switch (expression.GetExpressionClass()) {
    case duckdb::ExpressionClass::BOUND_FUNCTION: {
      auto const& function = expression.Cast<duckdb::BoundFunctionExpression>();
      if (!is_arithmetic(function) &&
          function.Function().GetErrorMode() == duckdb::FunctionErrors::CAN_THROW_RUNTIME_ERROR) {
        return false;
      }
      // A lambda's body is not among the children that are checked below.
      if (std::ranges::any_of(function.GetChildren(), [](auto const& child) {
            return child->GetExpressionClass() == duckdb::ExpressionClass::BOUND_LAMBDA;
          })) {
        return false;
      }
      break;
    }
    case duckdb::ExpressionClass::BOUND_CASE:
    case duckdb::ExpressionClass::BOUND_CONJUNCTION: break;
    default: return false;
  }
  bool safe = true;
  duckdb::ExpressionIterator::EnumerateChildren(expression, [&](duckdb::Expression const& child) {
    safe = safe && fails_only_through_arithmetic(child);
  });
  return safe;
}

}  // namespace sirius::planner
