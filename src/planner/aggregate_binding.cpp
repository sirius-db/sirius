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
#include "expression/aggregate_id.hpp"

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

bool is_host_builtin_count(duckdb::ClientContext& context,
                           duckdb::BoundAggregateFunction const& function,
                           std::size_t arity)
{
  auto& catalog = duckdb::Catalog::GetSystemCatalog(context);
  auto& entry   = catalog.GetEntry<duckdb::AggregateFunctionCatalogEntry>(
    context, duckdb::QualifiedName(catalog.GetName(), DEFAULT_SCHEMA, "count"));
  auto const& overloads = entry.functions.functions;
  auto const canonical  = std::ranges::find_if(overloads, [arity](auto const& candidate) {
    return candidate->GetSignature().GetParameters().size() == arity;
  });
  return canonical != overloads.end() && function.GetCallbacks() == (*canonical)->GetCallbacks();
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

bool supports_aggregate_filter(duckdb::BoundAggregateExpression const& aggregate)
{
  auto const id =
    sirius::from_duckdb_aggregate_name(aggregate.Function().GetName().GetIdentifierName());
  if (!id || aggregate.GetOrderBys() ||
      (aggregate.IsDistinct() && *id != sirius::aggregate_id::count)) {
    return false;
  }
  auto const& arguments = aggregate.GetChildren();
  switch (*id) {
    case sirius::aggregate_id::count_star: return arguments.empty();
    case sirius::aggregate_id::count:
    case sirius::aggregate_id::sum:
    case sirius::aggregate_id::sum_no_overflow:
    case sirius::aggregate_id::min:
    case sirius::aggregate_id::max:
    case sirius::aggregate_id::avg:
      return arguments.size() == 1 && !arguments[0]->GetReturnType().IsNested();
    default: return false;  // first, and any future id
  }
}

}  // namespace sirius::planner
