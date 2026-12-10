#pragma once

#include <duckdb/planner/expression/bound_operator_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/filter/dynamic_filter.hpp>
#include <duckdb/planner/filter/expression_filter.hpp>
#include <duckdb/planner/filter/table_filter_functions.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/table_filter_set.hpp>

#include <stdexcept>
#include <string>

namespace sirius::test {

inline duckdb::unique_ptr<duckdb::ExpressionFilter> constant_filter(
  duckdb::ExpressionType comparison, duckdb::Value constant, duckdb::LogicalType const& column_type)
{
  auto ref = duckdb::make_uniq<duckdb::BoundReferenceExpression>(column_type, 0);
  return duckdb::make_uniq<duckdb::ExpressionFilter>(duckdb::BoundComparisonExpression::Create(
    comparison,
    std::move(ref),
    duckdb::make_uniq<duckdb::BoundConstantExpression>(std::move(constant))));
}

inline duckdb::unique_ptr<duckdb::ExpressionFilter> constant_filter(
  duckdb::ExpressionType comparison, duckdb::Value constant)
{
  auto type = constant.type();
  return constant_filter(comparison, std::move(constant), type);
}

inline duckdb::unique_ptr<duckdb::ExpressionFilter> null_filter(duckdb::LogicalType const& type,
                                                                bool is_not_null = false)
{
  return duckdb::make_uniq<duckdb::ExpressionFilter>(
    duckdb::ExpressionFilter::CreateNullCheckExpression(
      duckdb::make_uniq<duckdb::BoundReferenceExpression>(type, 0),
      is_not_null ? duckdb::ExpressionType::OPERATOR_IS_NOT_NULL
                  : duckdb::ExpressionType::OPERATOR_IS_NULL));
}

inline duckdb::unique_ptr<duckdb::ExpressionFilter> in_filter(duckdb::vector<duckdb::Value> values)
{
  auto ref = duckdb::make_uniq<duckdb::BoundReferenceExpression>(values.at(0).type(), 0);
  return duckdb::make_uniq<duckdb::ExpressionFilter>(
    duckdb::ExpressionFilter::CreateInExpression(std::move(ref), std::move(values)));
}

inline duckdb::unique_ptr<duckdb::ExpressionFilter> conjunction_filter(
  duckdb::ExpressionType type,
  duckdb::unique_ptr<duckdb::TableFilter> left,
  duckdb::unique_ptr<duckdb::TableFilter> right)
{
  auto expr = duckdb::make_uniq<duckdb::BoundConjunctionExpression>(type);
  expr->GetChildrenMutable().push_back(std::move(left->Cast<duckdb::ExpressionFilter>().expr));
  expr->GetChildrenMutable().push_back(std::move(right->Cast<duckdb::ExpressionFilter>().expr));
  return duckdb::make_uniq<duckdb::ExpressionFilter>(std::move(expr));
}

inline duckdb::unique_ptr<duckdb::ExpressionFilter> optional_filter(
  duckdb::unique_ptr<duckdb::TableFilter> child, duckdb::LogicalType const& type)
{
  return duckdb::make_uniq<duckdb::ExpressionFilter>(duckdb::CreateOptionalFilterExpression(
    std::move(child->Cast<duckdb::ExpressionFilter>().expr), type));
}

inline duckdb::unique_ptr<duckdb::ExpressionFilter> dynamic_filter(duckdb::LogicalType const& type)
{
  return duckdb::make_uniq<duckdb::ExpressionFilter>(duckdb::CreateDynamicFilterExpression(
    duckdb::make_shared_ptr<duckdb::DynamicFilterData>(
      duckdb::ExpressionType::COMPARE_GREATERTHANOREQUALTO, duckdb::Value(type)),
    type));
}

/// Add `column IN (values)`, wrapped as an optional filter, to @p get, which must read @p column
/// and have no filter on it yet.
inline void add_optional_in_filter(duckdb::LogicalGet& get,
                                   std::string const& column,
                                   duckdb::vector<duckdb::Value> values)
{
  auto const& ids = get.GetColumnIds();
  for (duckdb::idx_t slot = 0; slot < ids.size(); ++slot) {
    auto const base = ids[slot].GetPrimaryIndex();
    if (base < get.names.size() && get.names[base].GetIdentifierName() == column) {
      auto const type = values.at(0).type();
      get.table_filters.PushFilter(duckdb::ProjectionIndex(slot),
                                   optional_filter(in_filter(std::move(values)), type));
      return;
    }
  }
  throw std::invalid_argument("add_optional_in_filter: the scan does not read " + column);
}

/// Whether a table filter of @p get is an optional filter at its root.
inline bool has_optional_filter(duckdb::LogicalGet const& get)
{
  for (auto const& entry : get.table_filters) {
    if (duckdb::ExpressionFilter::IsRootOptionalFilter(entry.Filter())) { return true; }
  }
  return false;
}

}  // namespace sirius::test
