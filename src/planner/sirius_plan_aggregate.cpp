/*
 * Copyright 2025, Sirius Contributors.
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

#include "core_functions/aggregate/distributive_functions.hpp"
#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/aggregate_function_catalog_entry.hpp"
#include "duckdb/execution/operator/aggregate/physical_hash_aggregate.hpp"
#include "duckdb/execution/operator/aggregate/physical_perfecthash_aggregate.hpp"
#include "duckdb/execution/physical_plan_generator.hpp"
#include "duckdb/function/aggregate/distributive_function_utils.hpp"
#include "duckdb/function/aggregate/distributive_functions.hpp"
#include "duckdb/function/create_sort_key.hpp"
#include "duckdb/function/function_binder.hpp"
#include "duckdb/function/scalar/generic_functions.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/main/settings.hpp"
#include "duckdb/parser/expression_map.hpp"
#include "duckdb/planner/bound_result_modifier.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "expression/aggregate_id.hpp"
#include "expression/ast/from_duckdb.hpp"
#include "expression/ast/node.hpp"
#include "expression/ast/reference.hpp"
#include "helper/type_conversions.hpp"
#include "log/logging.hpp"
#include "memory/size_arithmetic.hpp"
#include "op/sirius_physical_dense_count_join.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_projection.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "op/sirius_physical_ungrouped_aggregate.hpp"
#include "planner/aggregate_binding.hpp"
#include "planner/decimal_sum_input_bounds.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "planner/sirius_plan_projection_utils.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace sirius::planner {

namespace {

// Translate a vector of DuckDB expressions into Sirius AST nodes at the planner
// boundary. The source vector is drained; size and order are preserved. If
// from_duckdb declines an unsupported shape (e.g. a create_sort_key the ordered-first
// decode left in an aggregate's input), it returns null — which the downstream
// aggregate/projection operators cannot represent. Rather than build a GPU plan
// containing null nodes (which crashes at execution time), throw here so the
// query falls back to DuckDB's CPU execution.
duckdb::vector<std::unique_ptr<sirius::ast::node>> translate_expressions(
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> exprs)
{
  duckdb::vector<std::unique_ptr<sirius::ast::node>> out;
  out.reserve(exprs.size());
  for (auto& e : exprs) {
    auto translated = e ? sirius::ast::from_duckdb(*e) : nullptr;
    if (e && translated == nullptr) {
      throw duckdb::NotImplementedException(
        "Unsupported expression in aggregate (falling back to CPU): " + e->ToString());
    }
    out.push_back(std::move(translated));
  }
  return out;
}

// Policy gate for the aggregate FILTER clause. Mask-to-null lowering supports unordered
// NULL-skipping aggregates only. COUNT(DISTINCT) is one: its COLLECT_SET excludes NULLs, so the
// masked rows never reach the set. The GPU runs no other DISTINCT aggregate. The mask's ELSE
// branch is a NULL of the input type, and the GPU evaluator has no scalar of a nested type, such
// as the STRUCT input of COUNT(DISTINCT (a, b)). Reject ORDER BY before child planning and sorted
// binding can append sort keys to the aggregate arguments.
void throw_if_aggregate_filter_unsupported(duckdb::BoundAggregateExpression const& aggr)
{
  auto const id = sirius::from_duckdb_aggregate_name(aggr.Function().GetName().GetIdentifierName());
  // A FIRST's FILTER becomes its row selector's eligibility mask, which masks no input.
  if (id == sirius::aggregate_id::first) { return; }
  bool supported = id.has_value() && !aggr.GetOrderBys() &&
                   (!aggr.IsDistinct() || *id == sirius::aggregate_id::count);
  if (supported) {
    switch (*id) {
      case sirius::aggregate_id::count_star: supported = aggr.GetChildren().empty(); break;
      case sirius::aggregate_id::count:
      case sirius::aggregate_id::sum:
      case sirius::aggregate_id::sum_no_overflow:
      case sirius::aggregate_id::min:
      case sirius::aggregate_id::max:
      case sirius::aggregate_id::avg: supported = aggr.GetChildren().size() == 1; break;
      default: supported = false; break;  // any future id
    }
  }
  supported =
    supported && std::none_of(aggr.GetChildren().begin(),
                              aggr.GetChildren().end(),
                              [](auto const& child) { return child->GetReturnType().IsNested(); });
  if (!supported) {
    throw duckdb::NotImplementedException(
      "Aggregate FILTER not supported on GPU (falling back to CPU): " + aggr.ToString());
  }
}

// CASE WHEN <filter> THEN <value> ELSE NULL END. SQL FILTER passes only TRUE; the CASE lowering
// (cudf::copy_if_else) routes both FALSE and NULL mask entries to the ELSE branch, so
// three-valued filters (e.g. mark-join columns) mask out correctly.
duckdb::unique_ptr<duckdb::Expression> make_filter_mask(
  duckdb::unique_ptr<duckdb::Expression> filter, duckdb::unique_ptr<duckdb::Expression> value)
{
  auto null_else =
    duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value(value->GetReturnType()));
  return duckdb::make_uniq<duckdb::BoundCaseExpression>(
    std::move(filter), std::move(value), std::move(null_else));
}

// Recurse through expression tree at root @p expression to find any ordered functions
bool has_ordered_function(duckdb::Expression const& expression)
{
  if (expression.GetExpressionClass() == duckdb::ExpressionClass::BOUND_FUNCTION &&
      expression.Cast<duckdb::BoundFunctionExpression>().Function().RequiresOrderedExecution()) {
    return true;
  }
  bool ordered = false;
  duckdb::ExpressionIterator::EnumerateChildren(expression, [&](duckdb::Expression const& child) {
    ordered = ordered || has_ordered_function(child);
  });
  return ordered;
}

bool can_share_expression(duckdb::Expression const& expression)
{
  return expression.IsConsistent() && !expression.IsVolatile() && !has_ordered_function(expression);
}

// Only generated mask predicates are considered here. Group expressions and user CASE inputs retain
// their evaluation boundaries. Discover matches before changing any borrowed expression-map keys.
duckdb::unique_ptr<sirius::op::sirius_physical_operator> project_shared_filter_predicates(
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> child,
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>>& expressions,
  duckdb::vector<duckdb::idx_t> const& masked_columns)
{
  // Deduplicate the mask predicates into @c groups
  duckdb::expression_map_t<duckdb::idx_t> predicates;
  duckdb::vector<duckdb::vector<duckdb::idx_t>> groups;
  for (auto const column : masked_columns) {
    auto const& mask = expressions[column]->Cast<duckdb::BoundCaseExpression>();
    D_ASSERT(mask.CaseChecks().size() == 1);
    auto const& predicate = *mask.CaseChecks()[0].when_expr;
    if (predicate.GetExpressionClass() == duckdb::ExpressionClass::BOUND_CONSTANT ||
        predicate.GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF ||
        !can_share_expression(predicate)) {
      continue;
    }
    auto const [entry, inserted] = predicates.try_emplace(predicate, groups.size());
    if (inserted) { groups.emplace_back(); }
    groups[entry->second].push_back(column);
  }
  predicates.clear();

  auto const input_width = child->types.size();
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> shared_predicates;
  for (auto const& group : groups) {
    if (group.size() < 2) { continue; }
    auto const index = input_width + shared_predicates.size();
    auto& first      = expressions[group[0]]->Cast<duckdb::BoundCaseExpression>();
    shared_predicates.push_back(std::move(first.CaseChecksMutable()[0].when_expr));
    for (auto const column : group) {
      auto& mask = expressions[column]->Cast<duckdb::BoundCaseExpression>();
      mask.CaseChecksMutable()[0].when_expr =
        duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::BOOLEAN, index);
    }
  }
  if (shared_predicates.empty()) { return child; }

  duckdb::vector<std::unique_ptr<sirius::ast::node>> projected;
  duckdb::vector<sirius::logical_type> types;
  for (auto& predicate : translate_expressions(std::move(shared_predicates))) {
    types.push_back(sirius::logical_type::make(sirius::type_id::BOOLEAN));
    projected.push_back(std::move(predicate));
  }
  auto const estimated_cardinality = child->estimated_cardinality;
  return push_appending_projection(
    std::move(child), std::move(projected), std::move(types), estimated_cardinality);
}

bool is_first(duckdb::BoundAggregateExpression const& aggregate)
{
  return sirius::from_duckdb_aggregate_name(aggregate.Function().GetName().GetIdentifierName()) ==
         sirius::aggregate_id::first;
}

// Whether row order cannot change @p aggregate's result, so its ORDER BY can be dropped. Until
// #2537 settles floating aggregates, a floating sum or average is not, since its rounding follows
// the order DuckDB adds in.
bool ignores_row_order(duckdb::BoundAggregateExpression const& aggregate)
{
  auto const id =
    sirius::from_duckdb_aggregate_name(aggregate.Function().GetName().GetIdentifierName());
  if (!id) { return false; }
  switch (*id) {
    case sirius::aggregate_id::min:
    case sirius::aggregate_id::max:
    case sirius::aggregate_id::count:
    case sirius::aggregate_id::count_star: return true;
    case sirius::aggregate_id::sum:
    case sirius::aggregate_id::sum_no_overflow:
    case sirius::aggregate_id::avg: {
      auto const& input = aggregate.GetChildren()[0]->GetReturnType();
      return input.IsIntegral() || input.id() == duckdb::LogicalTypeId::DECIMAL;
    }
    default: return false;
  }
}

// Whether @p signature is one of @p builtins' overloads. An overload registered under a built-in's
// name joins its catalog set, so the name alone does not identify DuckDB's function.
bool is_builtin_overload(duckdb::FunctionSignature const& signature,
                         duckdb::AggregateFunctionSet const& builtins)
{
  return std::ranges::any_of(builtins.functions, [&](auto const& builtin) {
    return builtin->GetSignature().IsSameOverload(signature);
  });
}

using builtin_set = duckdb::AggregateFunctionSet const& (*)();

template <class FUNCTION>
duckdb::AggregateFunctionSet const& builtin_overloads()
{
  static auto const functions = FUNCTION::GetFunctions();
  return functions;
}

// f(v, t) that returns v from the row with the smallest t, or the largest when `reverse`, and so
// decodes to an ordered FIRST. DuckDB names each alias's binding after the alias.
struct selector_function {
  std::string_view name;
  bool reverse;           // True for the max forms, which rank t descending
  bool skips_null_value;  // A row whose v is NULL is never chosen
  builtin_set overloads;  // DuckDB's own overloads of the function
  builtin_set collated;   // min or max when DuckDB binds it as this function over a collation key
};

constexpr std::array<selector_function, 8> selector_functions{{
  {"arg_min", false, true, builtin_overloads<duckdb::ArgMinFun>, builtin_overloads<duckdb::MinFun>},
  {"argmin", false, true, builtin_overloads<duckdb::ArgMinFun>, nullptr},
  {"min_by", false, true, builtin_overloads<duckdb::ArgMinFun>, nullptr},
  {"arg_max", true, true, builtin_overloads<duckdb::ArgMaxFun>, builtin_overloads<duckdb::MaxFun>},
  {"argmax", true, true, builtin_overloads<duckdb::ArgMaxFun>, nullptr},
  {"max_by", true, true, builtin_overloads<duckdb::ArgMaxFun>, nullptr},
  {"arg_min_null", false, false, builtin_overloads<duckdb::ArgMinNullFun>, nullptr},
  {"arg_max_null", true, false, builtin_overloads<duckdb::ArgMaxNullFun>, nullptr},
}};

// The two-argument form of a selector function, which DuckDB also produces from first, last and
// any_value under an ORDER BY. Matched by name and by DuckDB's own overloads.
selector_function const* find_selector_function(duckdb::BoundAggregateExpression const& aggregate)
{
  if (aggregate.GetChildren().size() != 2) { return nullptr; }
  auto const& name = aggregate.Function().GetName().GetIdentifierName();
  auto const found = std::ranges::find_if(
    selector_functions, [&](selector_function const& function) { return function.name == name; });
  if (found == selector_functions.end()) { return nullptr; }
  auto const& signature = aggregate.Function().GetDefinition()->GetSignature();
  // Only a collated bind pairs two children with min's or max's one-parameter definition.
  bool const builtin = is_builtin_overload(signature, found->overloads()) ||
                       (found->collated && signature.GetParameterCount() == 1 &&
                        is_builtin_overload(signature, found->collated()));
  return builtin ? &*found : nullptr;
}

bool is_any_value(duckdb::BoundAggregateExpression const& aggregate)
{
  return aggregate.Function().GetName().GetIdentifierName() == "any_value" &&
         is_builtin_overload(aggregate.Function().GetDefinition()->GetSignature(),
                             builtin_overloads<duckdb::AnyValueFun>());
}

// DuckDB's create_sort_key(k1, 'm1', ...) with every modifier a non-NULL constant.
bool is_decodable_sort_key(duckdb::Expression const& expression)
{
  if (expression.GetExpressionClass() != duckdb::ExpressionClass::BOUND_FUNCTION) { return false; }
  auto const& sort_key = expression.Cast<duckdb::BoundFunctionExpression>();
  auto const& terms    = sort_key.GetChildren();
  if (sort_key.Function().GetName().GetIdentifierName() != "create_sort_key" ||
      !sort_key.Function().GetDefinition()->GetSignature().IsSameOverload(
        duckdb::CreateSortKeyFun::GetFunction().GetSignature()) ||
      terms.empty() || terms.size() % 2 != 0) {
    return false;
  }
  for (std::size_t i = 1; i < terms.size(); i += 2) {
    if (terms[i]->GetExpressionClass() != duckdb::ExpressionClass::BOUND_CONSTANT ||
        terms[i]->Cast<duckdb::BoundConstantExpression>().GetValue().IsNull()) {
      return false;
    }
  }
  return true;
}

// Number of references to column @p index of the child anywhere in @p expression.
std::size_t count_references(duckdb::Expression const& expression, duckdb::idx_t index)
{
  std::size_t count = 0;
  if (expression.GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF &&
      expression.Cast<duckdb::BoundReferenceExpression>().Index() == index) {
    ++count;
  }
  duckdb::ExpressionIterator::EnumerateChildren(
    expression, [&](duckdb::Expression const& child) { count += count_references(child, index); });
  return count;
}

// DuckDB's common-subexpression pass moves a create_sort_key that several ordered FIRSTs, LASTs or
// ANY_VALUEs share into the projection below, leaving arg_min_null(v, #i), arg_max_null(v, #i) or
// arg_min(v, #i). When only such aggregates read #i, puts the sort key back inline over key
// columns: #i becomes the first key, the others are appended, and a key already projected elsewhere
// reads that column.
void inline_shared_sort_keys(duckdb::LogicalAggregate& op)
{
  if (op.children[0]->type != duckdb::LogicalOperatorType::LOGICAL_PROJECTION) { return; }
  auto& projection = op.children[0]->Cast<duckdb::LogicalProjection>();
  if (projection.types.size() != projection.expressions.size()) { return; }
  std::map<duckdb::idx_t, std::vector<duckdb::BoundAggregateExpression*>> readers;
  for (auto& expression : op.expressions) {
    auto& aggregate = expression->Cast<duckdb::BoundAggregateExpression>();
    if (find_selector_function(aggregate) == nullptr) { continue; }
    auto const& key = *aggregate.GetChildren()[1];
    if (key.GetExpressionClass() != duckdb::ExpressionClass::BOUND_REF) { continue; }
    auto const index = key.Cast<duckdb::BoundReferenceExpression>().Index();
    if (index < projection.expressions.size() &&
        is_decodable_sort_key(*projection.expressions[index])) {
      readers[index].push_back(&aggregate);
    }
  }
  for (auto const& [index, aggregates] : readers) {
    std::size_t uses = 0;
    for (auto const* expressions : {&op.groups, &op.expressions}) {
      for (auto const& expression : *expressions) {
        uses += count_references(*expression, index);
      }
    }
    // Rewriting the column would change what any other reader sees.
    if (uses != aggregates.size()) { continue; }

    // Owns the sort key until the iteration ends, so `terms` never outlives its node.
    auto const sort_key = std::move(projection.expressions[index]);
    auto& terms         = sort_key->Cast<duckdb::BoundFunctionExpression>().GetChildrenMutable();
    auto inline_key     = sort_key->Copy();
    auto& inline_terms  = inline_key->Cast<duckdb::BoundFunctionExpression>().GetChildrenMutable();
    projection.types[index]       = terms[0]->GetReturnType();
    projection.expressions[index] = terms[0]->Copy();
    for (std::size_t term = 0; term < terms.size(); term += 2) {
      // An equal column already projected is reused, so equal orders decode to equal references.
      auto const& expressions = projection.expressions;
      auto const reused       = std::ranges::find_if(expressions, [&](auto const& projected) {
        return &projected != &expressions[index] && projected->Equals(*terms[term]);
      });
      auto column             = static_cast<duckdb::idx_t>(reused - expressions.begin());
      if (reused == expressions.end()) {
        column = term == 0 ? index : expressions.size();
        if (term != 0) {
          projection.types.push_back(terms[term]->GetReturnType());
          projection.expressions.push_back(terms[term]->Copy());
        }
      }
      inline_terms[term] =
        duckdb::make_uniq<duckdb::BoundReferenceExpression>(terms[term]->GetReturnType(), column);
    }
    for (auto* aggregate : aggregates) {
      aggregate->GetChildrenMutable()[1] = inline_key->Copy();
    }
  }
}

// Whether the eligibility FILTER may test @p input for NULL: it evaluates the input a second time,
// and cuDF's AST, which evaluates the mask, cannot test a nested value for NULL.
bool can_test_for_null(duckdb::Expression const& input)
{
  return can_share_expression(input) && !input.GetReturnType().IsNested();
}

duckdb::unique_ptr<duckdb::Expression> is_not_null(duckdb::unique_ptr<duckdb::Expression> input)
{
  auto test = duckdb::make_uniq<duckdb::BoundOperatorExpression>(
    duckdb::ExpressionType::OPERATOR_IS_NOT_NULL, duckdb::LogicalType::BOOLEAN);
  test->GetChildrenMutable().push_back(std::move(input));
  return test;
}

// The ORDER BY and FILTER of the first(v) an aggregate decodes to. The FILTER terms are AND-ed.
struct decoded_first {
  duckdb::unique_ptr<duckdb::BoundOrderModifier> order_by;
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> filter_terms;
};

// An ORDER BY with no keys orders nothing, so it counts as none.
bool has_order_by(duckdb::BoundAggregateExpression const& aggregate)
{
  return aggregate.GetOrderBys() && !aggregate.GetOrderBys()->orders.empty();
}

// Decodes f(v, t) [ORDER BY o]. It orders by t, or by a create_sort_key's terms, reversed for the
// max forms, then by o. Its FILTER terms are t IS NOT NULL unless t is a sort key, and v IS NOT
// NULL unless f is a _null form. Moves t, or its terms, and o out of @p aggregate.
decoded_first decode_selector_function(selector_function const& function,
                                       duckdb::BoundAggregateExpression& aggregate)
{
  auto& children = aggregate.GetChildrenMutable();
  decoded_first decoded;
  decoded.order_by   = duckdb::make_uniq<duckdb::BoundOrderModifier>();
  auto const add_key = [&](duckdb::OrderModifiers modifiers,
                           duckdb::unique_ptr<duckdb::Expression> key) {
    if (function.reverse) {
      modifiers.order_type = modifiers.order_type == duckdb::OrderType::ASCENDING
                               ? duckdb::OrderType::DESCENDING
                               : duckdb::OrderType::ASCENDING;
      modifiers.null_type  = modifiers.null_type == duckdb::OrderByNullType::NULLS_FIRST
                               ? duckdb::OrderByNullType::NULLS_LAST
                               : duckdb::OrderByNullType::NULLS_FIRST;
    }
    decoded.order_by->orders.emplace_back(
      modifiers.order_type, modifiers.null_type, std::move(key));
  };
  if (is_decodable_sort_key(*children[1])) {
    auto& terms = children[1]->Cast<duckdb::BoundFunctionExpression>().GetChildrenMutable();
    for (std::size_t i = 0; i < terms.size(); i += 2) {
      add_key(duckdb::OrderModifiers::Parse(
                terms[i + 1]->Cast<duckdb::BoundConstantExpression>().GetValue().ToString()),
              std::move(terms[i]));
    }
  } else {
    decoded.filter_terms.push_back(is_not_null(children[1]->Copy()));
    add_key({duckdb::OrderType::ASCENDING, duckdb::OrderByNullType::NULLS_LAST},
            std::move(children[1]));
  }
  // The function's own ORDER BY breaks ties on t, in its own direction.
  if (auto& own = aggregate.GetOrderBysMutable()) {
    for (auto& key : own->orders) {
      decoded.order_by->orders.push_back(std::move(key));
    }
  }
  if (function.skips_null_value) {
    decoded.filter_terms.push_back(is_not_null(children[0]->Copy()));
  }
  return decoded;
}

// Decodes any_value(v [ORDER BY o]): ORDER BY o when o has keys, and the FILTER term
// v IS NOT NULL. Moves o out of @p aggregate when it has keys.
decoded_first decode_any_value(duckdb::BoundAggregateExpression& aggregate)
{
  decoded_first decoded;
  if (has_order_by(aggregate)) { decoded.order_by = std::move(aggregate.GetOrderBysMutable()); }
  decoded.filter_terms.push_back(is_not_null(aggregate.GetChildren()[0]->Copy()));
  return decoded;
}

// Binds min(v) [FILTER p] in place of any_value(v) [FILTER p]. Both return a non-NULL v of the
// group, so either answer is right. Returns null when min would order v by a collation key, as it
// does for a collated VARCHAR.
duckdb::unique_ptr<duckdb::Expression> any_value_as_min(
  duckdb::ClientContext& context, duckdb::BoundAggregateExpression const& aggregate)
{
  auto const& value  = *aggregate.GetChildren()[0];
  auto const& filter = aggregate.GetFilter();
  auto min           = bind_builtin_aggregate(
    context, "min", value.GetReturnType(), value.Copy(), filter ? filter->Copy() : nullptr);
  if (min->GetChildren().size() != 1) { return nullptr; }
  min->SetAlias(aggregate.GetAlias());
  min->SetQueryLocation(aggregate.GetQueryLocation());
  return min;
}

// Binds first(v) with @p decoded's ORDER BY and its FILTER terms AND-ed with the aggregate's own
// FILTER, keeping the aggregate's alias and query location. Moves v and that FILTER out.
duckdb::unique_ptr<duckdb::Expression> bind_first(duckdb::ClientContext& context,
                                                  duckdb::BoundAggregateExpression& aggregate,
                                                  decoded_first decoded)
{
  if (auto& filter = aggregate.GetFilterMutable()) {
    decoded.filter_terms.push_back(std::move(filter));
  }
  duckdb::unique_ptr<duckdb::Expression> eligibility;
  if (!decoded.filter_terms.empty()) {
    eligibility = duckdb::BoundConjunctionExpression::Create(
      duckdb::ExpressionType::CONJUNCTION_AND, std::move(decoded.filter_terms));
  }
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> value;
  value.push_back(std::move(aggregate.GetChildrenMutable()[0]));
  auto const value_type = value[0]->GetReturnType();
  duckdb::FunctionBinder binder(context);
  // DISTINCT never changes the row first picks, so the first is bound without it.
  auto first = binder.BindAggregateFunction(duckdb::FirstFunctionGetter::GetFunction(value_type),
                                            std::move(value),
                                            std::move(eligibility),
                                            duckdb::AggregateType::NON_DISTINCT);
  first->GetOrderBysMutable() = std::move(decoded.order_by);
  first->SetAlias(aggregate.GetAlias());
  first->SetQueryLocation(aggregate.GetQueryLocation());
  return first;
}

// Rebuilds a selector function f(v, t) [ORDER BY o] [FILTER p] as first(v ORDER BY t, o) FILTER
// (its NULL checks [AND p]), an unordered any_value(v) [FILTER p] as min(v) [FILTER p], and any
// other any_value(v [ORDER BY o]) [FILTER p] as first(v [ORDER BY o]) FILTER (v IS NOT NULL [AND
// p]). Other expressions, an exported state, an unordered any_value over a nested v, and f or any
// other any_value over an input the FILTER would test for NULL that is volatile or nested, are left
// alone.
void decode_row_selector(duckdb::ClientContext& context,
                         duckdb::unique_ptr<duckdb::Expression>& expression)
{
  auto& aggregate      = expression->Cast<duckdb::BoundAggregateExpression>();
  auto const& children = aggregate.GetChildren();
  auto const* function = find_selector_function(aggregate);
  bool const any_value = is_any_value(aggregate) && children.size() == 1;
  if ((function == nullptr && !any_value) ||
      aggregate.StateExportMode() == duckdb::AggregateStateExportMode::STATE_EXPORT) {
    return;
  }
  if (any_value && !has_order_by(aggregate)) {
    if (children[0]->GetReturnType().IsNested()) { return; }
    if (auto min = any_value_as_min(context, aggregate)) {
      expression = std::move(min);
      return;
    }
  }
  bool const skips_null_value = function == nullptr || function->skips_null_value;
  if ((skips_null_value && !can_test_for_null(*children[0])) ||
      (function != nullptr && !is_decodable_sort_key(*children[1]) &&
       !can_test_for_null(*children[1]))) {
    return;
  }
  expression = bind_first(context,
                          aggregate,
                          function != nullptr ? decode_selector_function(*function, aggregate)
                                              : decode_any_value(aggregate));
}

duckdb::AggregateFunctionCatalogEntry& builtin_count_entry(duckdb::ClientContext& context)
{
  auto& catalog = duckdb::Catalog::GetSystemCatalog(context);
  return catalog.GetEntry<duckdb::AggregateFunctionCatalogEntry>(
    context, duckdb::QualifiedName(catalog.GetName(), DEFAULT_SCHEMA, "count"));
}

// Hoist groups and aggregate inputs, consuming every supported FILTER into a nullable CASE input.
// Structurally equal generated masks share one projected column only when the whole expression is
// consistent, nonvolatile, and does not require ordered execution. Filtered COUNT(*) is rebound to
// COUNT over its boolean mask before generic expression translation, and a FIRST's FILTER becomes a
// reference to its boolean mask.
duckdb::unique_ptr<sirius::op::sirius_physical_operator> extract_aggregate_expressions(
  duckdb::ClientContext& context,
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> child,
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>>& aggregates,
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>>& groups,
  duckdb::optional_ptr<duckdb::vector<duckdb::GroupingSet>> grouping_sets)
{
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> expressions;
  duckdb::vector<duckdb::LogicalType> types;
  duckdb::vector<duckdb::idx_t> masked_columns;
  // Keys borrow immutable heap nodes owned by expressions; moving their unique_ptrs does not move
  // the nodes. Clear the maps before translation drains those owners.
  duckdb::expression_map_t<duckdb::idx_t> masked_inputs;
  // Equal shareable FIRST values and ORDER BY keys share one projected column, so FIRSTs with equal
  // orders get equal slots and a value that is also its own key is carried once.
  duckdb::expression_map_t<duckdb::idx_t> first_inputs;
  auto project_input = [&](duckdb::unique_ptr<duckdb::Expression> expression, bool masked) {
    bool const shareable = masked && can_share_expression(*expression);
    if (shareable) {
      auto const found = masked_inputs.find(*expression);
      if (found != masked_inputs.end()) { return found->second; }
    }
    auto const index = expressions.size();
    types.push_back(expression->GetReturnType());
    expressions.push_back(std::move(expression));
    if (masked) { masked_columns.push_back(index); }
    if (shareable) { masked_inputs.emplace(*expressions.back(), index); }
    return index;
  };
  auto project_first_input = [&](duckdb::unique_ptr<duckdb::Expression> input) {
    bool const shareable = can_share_expression(*input);
    if (shareable) {
      auto const found = first_inputs.find(*input);
      if (found != first_inputs.end()) { return found->second; }
    }
    auto const index = project_input(std::move(input), false);
    if (shareable) { first_inputs.emplace(*expressions[index], index); }
    return index;
  };

  // Only FIRST keeps an ORDER BY, without the terms a group key makes constant. Another aggregate's
  // ORDER BY must simplify away, have no argument to order, or not change the result.
  for (auto& aggr : aggregates) {
    auto& bound_aggr = aggr->Cast<duckdb::BoundAggregateExpression>();
    auto& order_bys  = bound_aggr.GetOrderBysMutable();
    if (!order_bys) { continue; }
    if (sirius::from_duckdb_aggregate_name(bound_aggr.Function().GetName().GetIdentifierName()) ==
        sirius::aggregate_id::list) {
      throw duckdb::NotImplementedException(
        "list() ORDER BY is not supported on the GPU (falling back to CPU): " +
        bound_aggr.ToString());
    }
    if (order_bys->Simplify(groups, grouping_sets) || bound_aggr.GetChildren().empty() ||
        ignores_row_order(bound_aggr)) {
      order_bys.reset();
    } else if (!is_first(bound_aggr)) {
      throw duckdb::NotImplementedException(
        "An ORDER BY on an aggregate other than first() is not supported on the GPU (falling back "
        "to CPU): " +
        bound_aggr.ToString());
    }
  }
  for (auto& group : groups) {
    auto ref = duckdb::make_uniq<duckdb::BoundReferenceExpression>(group->GetReturnType(),
                                                                   expressions.size());
    types.push_back(group->GetReturnType());
    expressions.push_back(std::move(group));
    group = std::move(ref);
  }
  for (auto& aggr : aggregates) {
    auto& bound_aggr = aggr->Cast<duckdb::BoundAggregateExpression>();
    if (bound_aggr.GetFilterMutable()) { throw_if_aggregate_filter_unsupported(bound_aggr); }
    auto filter = std::move(bound_aggr.GetFilterMutable());  // consumes the filter
    // A FIRST keeps every row's value. Its row selector skips the rows the mask leaves NULL.
    duckdb::unique_ptr<duckdb::Expression> eligibility;
    if (is_first(bound_aggr)) { eligibility = std::move(filter); }

    // aggregates that have an argument
    for (auto& child_expr : bound_aggr.GetChildrenMutable()) {
      if (filter) { child_expr = make_filter_mask(filter->Copy(), std::move(child_expr)); }
      auto const type  = child_expr->GetReturnType();
      auto const index = is_first(bound_aggr)
                           ? project_first_input(std::move(child_expr))
                           : project_input(std::move(child_expr), filter != nullptr);
      child_expr       = duckdb::make_uniq<duckdb::BoundReferenceExpression>(type, index);
    }

    if (auto& order_bys = bound_aggr.GetOrderBysMutable()) {
      for (auto& key : order_bys->orders) {
        auto const type  = key.expression->GetReturnType();
        auto const index = project_first_input(std::move(key.expression));
        key.expression   = duckdb::make_uniq<duckdb::BoundReferenceExpression>(type, index);
      }
    }

    if (eligibility) {
      auto mask = make_filter_mask(
        std::move(eligibility),
        duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::BOOLEAN(true)));
      auto const index = project_input(std::move(mask), true);
      bound_aggr.GetFilterMutable() =
        duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::BOOLEAN, index);
    }

    // FILTERed aggregates with  no argument (currently, only COUNT(*))
    if (filter && bound_aggr.GetChildren().empty()) {
      auto mask = make_filter_mask(
        std::move(filter),
        duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::BOOLEAN(true)));
      auto const index = project_input(std::move(mask), true);
      // Convert filter expression into: CASE WHEN keep THEN TRUE ELSE NULL END
      duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> arguments;
      arguments.push_back(
        duckdb::make_uniq<duckdb::BoundReferenceExpression>(duckdb::LogicalType::BOOLEAN, index));
      auto& count = builtin_count_entry(context);
      auto function =
        count.functions.GetFunctionByArguments(context, {duckdb::LogicalType::BOOLEAN});
      duckdb::FunctionBinder binder(context);
      auto normalized = binder.BindAggregateFunction(std::move(function), std::move(arguments));
      normalized->SetAlias(bound_aggr.GetAlias());
      normalized->SetQueryLocation(bound_aggr.GetQueryLocation());
      aggr = std::move(normalized);
    }
  }
  masked_inputs.clear();
  first_inputs.clear();
  if (expressions.empty()) { return child; }
  child       = project_shared_filter_predicates(std::move(child), expressions, masked_columns);
  auto inputs = translate_expressions(std::move(expressions));
  // DuckDB computes an aggregate's arguments and FILTER on every row before it filters, so they
  // raise their errors even for the rows the FILTER drops.
  for (auto const column : masked_columns) {
    if (inputs[column] && inputs[column]->holds<sirius::ast::case_expr>()) {
      inputs[column]->get<sirius::ast::case_expr>().eager = true;
    }
  }
  auto const estimated_cardinality = child->estimated_cardinality;
  return push_projection(
    std::move(child), sirius::from_duckdb_vec(types), std::move(inputs), estimated_cardinality);
}

/// Column positions a fused COUNT-join reads from the two join inputs. Each index addresses the
/// output of the child it belongs to.
struct dense_count_join_detection {
  std::size_t preserved_child;
  std::size_t counted_child;
  std::size_t preserved_key_idx;
  std::size_t counted_key_idx;
  std::optional<std::size_t> counted_value_idx;  ///< nullopt for COUNT(*)
};

/// The number of output columns contributed by each side of a join
struct join_projection_layout {
  std::size_t left_output_count;
  std::size_t right_output_count;
};

static join_projection_layout join_output_layout(duckdb::LogicalComparisonJoin const& join)
{
  auto const left_width  = join.children[0]->types.size();
  auto const right_width = join.children[1]->types.size();
  D_ASSERT(std::ranges::all_of(join.left_projection_map,
                               [left_width](auto const index) { return index < left_width; }));
  D_ASSERT(std::ranges::all_of(join.right_projection_map,
                               [right_width](auto const index) { return index < right_width; }));
  return join_projection_layout{
    join.left_projection_map.empty() ? left_width : join.left_projection_map.size(),
    join.right_projection_map.empty() ? right_width : join.right_projection_map.size()};
}

// Convert a column position in the join's output [left, right] back into {child idx, original
// child col idx}.
static std::pair<std::size_t, std::size_t> resolve_join_output_column(
  duckdb::LogicalComparisonJoin const& join,
  join_projection_layout const& layout,
  std::size_t position)
{
  D_ASSERT(position < layout.left_output_count + layout.right_output_count);
  if (position < layout.left_output_count) {
    return {0, join.left_projection_map.empty() ? position : join.left_projection_map[position]};
  }
  auto const right_pos = position - layout.left_output_count;
  return {1, join.right_projection_map.empty() ? right_pos : join.right_projection_map[right_pos]};
}

// Whether a column-binding-resolved reference addresses an existing column of `types` and carries
// that column's type; assertion-only.
[[maybe_unused]] static bool ref_matches(duckdb::BoundReferenceExpression const& ref,
                                         duckdb::vector<duckdb::LogicalType> const& types)
{
  return ref.Index() < types.size() && ref.GetReturnType() == types[ref.Index()];
}

// Whether a subtree contains a producer with separate consumer-side output.
static bool contains_bespoke_producer(duckdb::LogicalOperator const& node)
{
  return node.type == duckdb::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE ||
         std::ranges::any_of(node.children,
                             [](auto const& child) { return contains_bespoke_producer(*child); });
}

// Whether a join input can feed a DENSE_COUNT_JOIN port. Two rules apply to the input's logical
// subtree.
//
// Root rule: a MATERIALIZED_CTE root streams its consumer-side output into the enclosing
// pipeline, and a CTE_REF root is a routing-only scan fed by a producer outside the join input,
// so neither delivers the input through a child-owned pipeline. Identity projections are elided
// during planning, so the root is found by looking through projections.
//
// Depth rule: a MATERIALIZED_CTE is excluded anywhere in the subtree.
// sirius_physical_dense_count_join::get_next_task_hint directs the task creator into the source
// operator of an unfinished producer pipeline, which can happen before that subtree's sizing
// partitions have negotiated a join mode, and a MARK hash join polled before sizing throws in
// sirius_physical_hash_join::refresh_cross_schedule instead of deferring.
static bool can_feed_dense_count_join(duckdb::LogicalOperator const& input)
{
  if (contains_bespoke_producer(input)) { return false; }
  auto const* root = &input;
  while (root->type == duckdb::LogicalOperatorType::LOGICAL_PROJECTION) {
    root = root->children[0].get();
  }
  switch (root->type) {
    case duckdb::LogicalOperatorType::LOGICAL_MATERIALIZED_CTE:
    case duckdb::LogicalOperatorType::LOGICAL_CTE_REF: return false;
    default: return true;
  }
}

// Recognize an aggregate whose public shape is the built-in COUNT(col) or COUNT(*): a name that
// maps to a count aggregate_id, matching arity, a BIGINT result, and no bind data. Whether the
// bound callbacks are the host's is settled by is_host_builtin_count once every cheaper check has
// passed.
static std::optional<sirius::aggregate_id> builtin_count_candidate_id(
  duckdb::BoundAggregateExpression const& aggr)
{
  auto const aggregate_id =
    sirius::from_duckdb_aggregate_name(aggr.Function().GetName().GetIdentifierName());
  if (!aggregate_id || (*aggregate_id != sirius::aggregate_id::count &&
                        *aggregate_id != sirius::aggregate_id::count_star)) {
    return std::nullopt;
  }
  std::size_t const expected_arity = *aggregate_id == sirius::aggregate_id::count ? 1 : 0;
  if (aggr.GetChildren().size() != expected_arity ||
      aggr.GetReturnType() != duckdb::LogicalType::BIGINT || aggr.BindInfo() != nullptr) {
    return std::nullopt;
  }
  return aggregate_id;
}

// Confirm a candidate COUNT is the built-in one by comparing its callbacks against the host system
// catalog's overload of the same arity. The loadable extension carries its own hidden DuckDB copy,
// so callbacks obtained from this DSO (e.g. CountStarFun::GetFunction()) have different addresses
// from the host-bound ones; only two host-owned function objects compare equal. This also rejects
// user aggregates that reuse COUNT's name.
static bool is_host_builtin_count(duckdb::ClientContext& context,
                                  duckdb::BoundAggregateFunction const& function,
                                  std::size_t arity)
{
  auto const& overloads = builtin_count_entry(context).functions.functions;
  auto const canonical  = std::ranges::find_if(overloads, [arity](auto const& candidate) {
    return candidate->GetSignature().GetParameters().size() == arity;
  });
  return canonical != overloads.end() && function.GetCallbacks() == (*canonical)->GetCallbacks();
}

static std::optional<dense_count_join_detection> detect_dense_count_join(
  duckdb::ClientContext& context, duckdb::LogicalAggregate const& op)
{
  if (op.groups.size() != 1 || op.grouping_sets.size() != 1 || op.grouping_sets[0].size() != 1 ||
      !op.grouping_functions.empty() || op.expressions.size() != 1) {
    return std::nullopt;
  }
  if (op.groups[0]->GetExpressionClass() != duckdb::ExpressionClass::BOUND_REF ||
      op.expressions[0]->GetExpressionClass() != duckdb::ExpressionClass::BOUND_AGGREGATE) {
    return std::nullopt;
  }
  auto const& aggr        = op.expressions[0]->Cast<duckdb::BoundAggregateExpression>();
  auto const aggregate_id = builtin_count_candidate_id(aggr);
  if (!aggregate_id || aggr.IsDistinct() || aggr.GetFilter() || aggr.GetOrderBys()) {
    return std::nullopt;
  }
  bool const is_count = *aggregate_id == sirius::aggregate_id::count;
  if (is_count &&
      aggr.GetChildren()[0]->GetExpressionClass() != duckdb::ExpressionClass::BOUND_REF) {
    return std::nullopt;
  }

  if (op.children[0]->type != duckdb::LogicalOperatorType::LOGICAL_COMPARISON_JOIN) {
    return std::nullopt;
  }
  auto const& join = op.children[0]->Cast<duckdb::LogicalComparisonJoin>();
  D_ASSERT(join.children.size() == 2);
  if (join.join_type != duckdb::JoinType::LEFT && join.join_type != duckdb::JoinType::RIGHT) {
    return std::nullopt;
  }
  if (join.conditions.size() != 1 || join.HasArbitraryConditions()) { return std::nullopt; }
  for (auto const& child : join.children) {
    if (!can_feed_dense_count_join(*child)) { return std::nullopt; }
  }

  auto const& cond = join.conditions[0];
  if (cond.GetComparisonType() != duckdb::ExpressionType::COMPARE_EQUAL ||
      cond.LeftReference()->GetExpressionClass() != duckdb::ExpressionClass::BOUND_REF ||
      cond.RightReference()->GetExpressionClass() != duckdb::ExpressionClass::BOUND_REF) {
    return std::nullopt;
  }
  auto const& left_ref  = cond.LeftReference()->Cast<duckdb::BoundReferenceExpression>();
  auto const& right_ref = cond.RightReference()->Cast<duckdb::BoundReferenceExpression>();
  D_ASSERT(ref_matches(left_ref, join.children[0]->types));
  D_ASSERT(ref_matches(right_ref, join.children[1]->types));
  auto const key_type_id = left_ref.GetReturnType().id();
  if (key_type_id != right_ref.GetReturnType().id() ||
      (key_type_id != duckdb::LogicalTypeId::INTEGER &&
       key_type_id != duckdb::LogicalTypeId::BIGINT)) {
    return std::nullopt;
  }

  std::size_t const preserved_child = join.join_type == duckdb::JoinType::LEFT ? 0 : 1;
  std::size_t const counted_child   = 1 - preserved_child;
  auto const& preserved_ref         = preserved_child == 0 ? left_ref : right_ref;
  auto const& counted_ref           = preserved_child == 0 ? right_ref : left_ref;
  auto const layout                 = join_output_layout(join);
  D_ASSERT(join.types.size() == layout.left_output_count + layout.right_output_count);

  auto const& group_ref = op.groups[0]->Cast<duckdb::BoundReferenceExpression>();
  D_ASSERT(ref_matches(group_ref, join.types));
  auto const [group_child, group_col] = resolve_join_output_column(join, layout, group_ref.Index());
  if (group_child != preserved_child || group_col != preserved_ref.Index()) { return std::nullopt; }

  // COUNT(col): the argument must come from the counted side (a preserved-side or computed
  // argument has different NULL semantics under the outer join).
  std::optional<std::size_t> counted_value_idx;
  if (is_count) {
    auto const& count_ref = aggr.GetChildren()[0]->Cast<duckdb::BoundReferenceExpression>();
    D_ASSERT(ref_matches(count_ref, join.types));
    auto const [count_child, count_col] =
      resolve_join_output_column(join, layout, count_ref.Index());
    if (count_child != counted_child) { return std::nullopt; }
    counted_value_idx = count_col;
  }

  if (!is_host_builtin_count(context, aggr.Function(), aggr.GetChildren().size())) {
    return std::nullopt;
  }
  return dense_count_join_detection{
    preserved_child, counted_child, preserved_ref.Index(), counted_ref.Index(), counted_value_idx};
}

/// Histogram budget in bytes, resolving the auto (0) setting to a share of GPU tier
/// capacity. An explicit non-zero setting wins; an unreadable space falls back to a constant.
[[nodiscard]] std::uint64_t resolve_dense_count_budget(duckdb::SiriusContext& sirius_ctx,
                                                       sirius::operator_params const& op_params)
{
  if (op_params.dense_count_join_max_bytes > 0) { return op_params.dense_count_join_max_bytes; }
  auto const& manager = sirius_ctx.get_memory_manager();
  // Smallest GPU: a task plans a full-width histogram on whichever device it lands on, so sizing
  // off the largest admits a histogram the smallest cannot hold.
  std::optional<std::uint64_t> capacity;
  for (auto const* space : manager.get_memory_spaces_for_tier(cucascade::memory::Tier::GPU)) {
    if (space == nullptr) { continue; }
    auto const space_bytes = space->get_max_memory();
    capacity               = capacity.has_value() ? std::min(*capacity, space_bytes) : space_bytes;
  }
  if (!capacity.has_value() || *capacity == 0) {
    return sirius::config::DENSE_COUNT_JOIN_FALLBACK_MAX_BYTES;
  }
  return static_cast<std::uint64_t>(static_cast<double>(*capacity) *
                                    op_params.dense_count_join_memory_fraction);
}

/// Slot width `dense_count_layout::plan` would choose; doubles once either side clears UINT32_MAX.
[[nodiscard]] std::size_t histogram_slot_bytes(std::size_t preserved_rows, std::size_t counted_rows)
{
  auto const wide = preserved_rows >= std::numeric_limits<std::uint32_t>::max() ||
                    counted_rows >= std::numeric_limits<std::uint32_t>::max();
  return wide ? sizeof(std::uint64_t) : sizeof(std::uint32_t);
}

/// Bytes the histogram would need, mirroring dense_count_layout::plan: presence plus counts
/// over the key range, at a slot width that doubles once either side clears UINT32_MAX rows.
/// The key range is unknown before execution, so the preserved cardinality stands in for it --
/// sound for dense keys, and an underestimate for sparse ones that the runtime gate catches.
/// Used by the planning gate; for what to reserve, see admitted_histogram_bytes.
[[nodiscard]] std::uint64_t estimated_histogram_bytes(std::size_t preserved_rows,
                                                      std::size_t counted_rows)
{
  return sirius::memory::saturating_mul(2 * histogram_slot_bytes(preserved_rows, counted_rows),
                                        preserved_rows);
}

/// Largest histogram `dense_admits` would still accept, which is what the operator must reserve
/// for: it allows up to 8 slots per preserved row (and 2 per input row), so the typical estimate
/// is up to 8x short. Mirroring those caps keeps the reservation tied to the row counts, unlike
/// the admission ceiling, which reports the whole budget once the input is large.
[[nodiscard]] std::uint64_t admitted_histogram_bytes(std::size_t preserved_rows,
                                                     std::size_t counted_rows,
                                                     std::uint64_t budget)
{
  using sirius::memory::saturating_add;
  using sirius::memory::saturating_mul;
  auto const slots = std::min(saturating_mul(8, preserved_rows),
                              saturating_mul(2, saturating_add(preserved_rows, counted_rows)));
  auto const bytes = saturating_mul(2 * histogram_slot_bytes(preserved_rows, counted_rows), slots);
  return std::min<std::uint64_t>(budget, bytes);
}

}  // namespace

duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::try_plan_dense_count_join(duckdb::LogicalAggregate& op)
{
  auto sirius_ctx = context.registered_state
                      ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                      : nullptr;
  if (!sirius_ctx) { return nullptr; }
  auto options          = duckdb::query_operator_options(context);
  auto const& op_params = *options;
  if (!op_params.enable_dense_count_join) { return nullptr; }

  auto const detection = detect_dense_count_join(context, op);
  if (!detection) { return nullptr; }
  auto& join = op.children[0]->Cast<duckdb::LogicalComparisonJoin>();

  // Mirror plan_comparison_join: capture cardinalities before create_plan drains the nodes.
  auto const preserved_cardinality =
    join.children[detection->preserved_child]->EstimateCardinality(context);
  auto const counted_cardinality =
    join.children[detection->counted_child]->EstimateCardinality(context);

  // Decline the fusion when the histogram cannot be admitted, rather than planning an
  // operator that can then only fall through to its sparse path. On a large counted side
  // that path costs far more than the ordinary join + aggregate this returns to, and a
  // decision made on an estimate is better wrong in this direction than the other.
  //
  // MUST run before create_plan, which drains the logical children: a nullptr returned
  // after it leaves the caller re-planning emptied nodes rather than falling back.
  auto const budget = resolve_dense_count_budget(*sirius_ctx, op_params);
  auto const histogram_bytes =
    estimated_histogram_bytes(preserved_cardinality, counted_cardinality);
  if (histogram_bytes > budget) {
    SIRIUS_LOG_INFO(
      "[sirius_plan_aggregate] NOT fusing COUNT-join: estimated histogram {} bytes over the {} "
      "byte budget (preserved est {} rows, counted est {} rows); planning the ordinary join + "
      "aggregate instead",
      histogram_bytes,
      budget,
      preserved_cardinality,
      counted_cardinality);
    return nullptr;
  }

  auto preserved                   = create_plan(*join.children[detection->preserved_child]);
  auto counted                     = create_plan(*join.children[detection->counted_child]);
  preserved->estimated_cardinality = preserved_cardinality;
  counted->estimated_cardinality   = counted_cardinality;

  SIRIUS_LOG_INFO(
    "[sirius_plan_aggregate] Fusing COUNT-join into DENSE_COUNT_JOIN: {} join, preserved child "
    "{} (key col {}, est {} rows), counted child {} (key col {}, {}, est {} rows)",
    join.join_type == duckdb::JoinType::LEFT ? "LEFT" : "RIGHT",
    detection->preserved_child,
    detection->preserved_key_idx,
    preserved_cardinality,
    detection->counted_child,
    detection->counted_key_idx,
    detection->counted_value_idx
      ? "COUNT(col " + std::to_string(*detection->counted_value_idx) + ")"
      : std::string("COUNT(*)"),
    counted_cardinality);

  auto fused = duckdb::make_uniq<sirius::op::sirius_physical_dense_count_join>(
    sirius::from_duckdb_vec(op.types),
    op.estimated_cardinality,
    detection->preserved_key_idx,
    detection->counted_key_idx,
    detection->counted_value_idx,
    budget,
    // The reservation gets the worst admissible sizing, not the typical one the gate above used.
    admitted_histogram_bytes(preserved_cardinality, counted_cardinality, budget),
    preserved_cardinality,
    counted_cardinality,
    op_params.hash_partition_bytes);
  fused->children.push_back(std::move(preserved));
  fused->children.push_back(std::move(counted));
  return fused;
}

namespace {

static uint32_t required_bits_for_value(uint32_t n)
{
  std::size_t required_bits = 0;
  while (n > 0) {
    n >>= 1;
    required_bits++;
  }
  return duckdb::UnsafeNumericCast<uint32_t>(required_bits);
}

template <class T>
duckdb::hugeint_t get_range_hugeint(const duckdb::BaseStatistics& nstats)
{
  return duckdb::Hugeint::Convert(duckdb::NumericStats::GetMax<T>(nstats)) -
         duckdb::Hugeint::Convert(duckdb::NumericStats::GetMin<T>(nstats));
}

static bool can_use_partitioned_aggregate(duckdb::ClientContext& context,
                                          duckdb::LogicalAggregate& op,
                                          sirius::op::sirius_physical_operator& child,
                                          duckdb::vector<duckdb::column_t>& partition_columns)
{
  if (op.grouping_sets.size() > 1 || !op.grouping_functions.empty()) { return false; }
  // check if the source is partitioned by the aggregate columns
  // figure out the columns we are grouping by
  for (auto& group_expr : op.groups) {
    // only support bound reference here
    if (group_expr->GetExpressionType() != duckdb::ExpressionType::BOUND_REF) { return false; }
    auto& ref = group_expr->Cast<duckdb::BoundReferenceExpression>();
    partition_columns.push_back(ref.Index());
  }
  // traverse the children of the aggregate to find the source operator
  duckdb::reference<sirius::op::sirius_physical_operator> child_ref(child);
  while (child_ref.get().type != sirius::op::SiriusPhysicalOperatorType::TABLE_SCAN) {
    auto& child_op = child_ref.get();
    switch (child_op.type) {
      case sirius::op::SiriusPhysicalOperatorType::PROJECTION: {
        // recompute partition columns
        auto& projection = child_op.Cast<sirius::op::sirius_physical_projection>();
        duckdb::vector<duckdb::column_t> new_columns;
        for (auto& partition_col : partition_columns) {
          // we only support bound reference here
          auto const* expr = projection.select_list[partition_col].get();
          if (expr == nullptr) { return false; }
          if (!expr->holds<sirius::ast::reference>()) { return false; }
          new_columns.push_back(expr->get<sirius::ast::reference>().column_index);
        }
        // continue into child node with new columns
        partition_columns = std::move(new_columns);
        child_ref         = *child_op.children[0];
        break;
      }
      case sirius::op::SiriusPhysicalOperatorType::FILTER:
        // continue into child operators
        child_ref = *child_op.children[0];
        break;
      default:
        // unsupported operator for partition pass-through
        return false;
    }
  }
  auto& table_scan = child_ref.get().Cast<sirius::op::sirius_physical_table_scan>();
  if (!table_scan.function.get_partition_info) {
    // this source does not expose partition information - skip
    return false;
  }
  // get the base columns by projecting over the projection_ids/column_ids
  if (!table_scan.projection_ids.empty()) {
    for (auto& partition_col : partition_columns) {
      if (partition_col >= table_scan.projection_ids.size()) { return false; }
      partition_col = table_scan.projection_ids[partition_col];
    }
  }
  duckdb::vector<duckdb::column_t> base_columns;
  for (const auto& partition_idx : partition_columns) {
    auto col_idx = partition_idx;
    col_idx      = table_scan.column_ids[col_idx].GetPrimaryIndex();
    base_columns.push_back(col_idx);
  }
  // check if the source operator is partitioned by the grouping columns
  duckdb::TableFunctionPartitionInput input(table_scan.bind_data.get(), base_columns);
  auto partition_info = table_scan.function.get_partition_info(context, input);
  if (partition_info != duckdb::TablePartitionInfo::SINGLE_VALUE_PARTITIONS) {
    // we only support single-value partitions currently
    return false;
  }
  // we have single value partitions!
  return true;
}

static bool can_use_perfect_hash_aggregate(duckdb::ClientContext& context,
                                           duckdb::LogicalAggregate& op,
                                           duckdb::vector<std::size_t>& bits_per_group)
{
  if (op.grouping_sets.size() > 1 || !op.grouping_functions.empty()) { return false; }
  std::size_t perfect_hash_bits = 0;
  for (std::size_t group_idx = 0; group_idx < op.groups.size(); group_idx++) {
    auto& group = op.groups[group_idx];
    auto& stats = op.group_stats[group_idx];

    switch (group->GetReturnType().InternalType()) {
      case duckdb::PhysicalType::INT8:
      case duckdb::PhysicalType::INT16:
      case duckdb::PhysicalType::INT32:
      case duckdb::PhysicalType::INT64:
      case duckdb::PhysicalType::UINT8:
      case duckdb::PhysicalType::UINT16:
      case duckdb::PhysicalType::UINT32:
      case duckdb::PhysicalType::UINT64: break;
      default:
        // we only support simple integer types for perfect hashing
        return false;
    }
    // check if the group has stats available
    auto& group_type = group->GetReturnType();
    if (!stats) {
      // no stats, but we might still be able to use perfect hashing if the type is small enough
      // for small types we can just set the stats to [type_min, type_max]
      switch (group_type.InternalType()) {
        case duckdb::PhysicalType::INT8:
        case duckdb::PhysicalType::INT16:
        case duckdb::PhysicalType::UINT8:
        case duckdb::PhysicalType::UINT16: break;
        default:
          // type is too large and there are no stats: skip perfect hashing
          return false;
      }
      // construct stats with the min and max value of the type
      stats = duckdb::NumericStats::CreateUnknown(group_type).ToUnique();
      duckdb::NumericStats::SetMin(*stats, duckdb::Value::MinimumValue(group_type));
      duckdb::NumericStats::SetMax(*stats, duckdb::Value::MaximumValue(group_type));
    }
    auto& nstats = *stats;

    if (!duckdb::NumericStats::HasMinMax(nstats)) { return false; }

    if (duckdb::NumericStats::Max(*stats) < duckdb::NumericStats::Min(*stats)) {
      // May result in underflow
      return false;
    }

    // we have a min and a max value for the stats: use that to figure out how many bits we have
    // we add two here, one for the NULL value, and one to make the computation one-indexed
    // (e.g. if min and max are the same, we still need one entry in total)
    duckdb::hugeint_t range_h;
    switch (group_type.InternalType()) {
      case duckdb::PhysicalType::INT8: range_h = get_range_hugeint<int8_t>(nstats); break;
      case duckdb::PhysicalType::INT16: range_h = get_range_hugeint<int16_t>(nstats); break;
      case duckdb::PhysicalType::INT32: range_h = get_range_hugeint<int32_t>(nstats); break;
      case duckdb::PhysicalType::INT64: range_h = get_range_hugeint<int64_t>(nstats); break;
      case duckdb::PhysicalType::UINT8: range_h = get_range_hugeint<uint8_t>(nstats); break;
      case duckdb::PhysicalType::UINT16: range_h = get_range_hugeint<uint16_t>(nstats); break;
      case duckdb::PhysicalType::UINT32: range_h = get_range_hugeint<uint32_t>(nstats); break;
      case duckdb::PhysicalType::UINT64: range_h = get_range_hugeint<uint64_t>(nstats); break;
      default:
        throw duckdb::InternalException(
          "Unsupported type for perfect hash (should be caught before)");
    }

    uint64_t range;
    if (!duckdb::Hugeint::TryCast(range_h, range)) { return false; }

    // bail out on any range bigger than 2^32
    if (range >= duckdb::NumericLimits<int32_t>::Maximum()) { return false; }

    range += 2;
    // figure out how many bits we need
    std::size_t required_bits = required_bits_for_value(duckdb::UnsafeNumericCast<uint32_t>(range));
    bits_per_group.push_back(required_bits);
    perfect_hash_bits += required_bits;
    // check if we have exceeded the bits for the hash
    if (perfect_hash_bits > duckdb::Settings::Get<duckdb::PerfectHtThresholdSetting>(context)) {
      // too many bits for perfect hash
      return false;
    }
  }
  for (auto& expression : op.expressions) {
    auto& aggregate = expression->Cast<duckdb::BoundAggregateExpression>();
    if (aggregate.IsDistinct() || !aggregate.Function().HasStateCombineCallback()) {
      // distinct aggregates are not supported in perfect hash aggregates
      return false;
    }
  }
  return true;
}

/// Plan an aggregate with several grouping sets or GROUPING() functions on top of @p child.
///
/// The plan is a grouped aggregate with a projection on top:
/// - the grouped aggregate outputs the columns keys, set id, grouping functions, aggregates.
///   See `gpu_aggregate_impl::local_grouping_sets_aggregate()`
/// - the projection reorders them to DuckDB's output columns keys, aggregates, grouping
///   functions, and drops the set id
duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan_grouping_sets_aggregate(
  duckdb::LogicalAggregate& op,
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> child,
  duckdb::TupleDataValidityType group_validity,
  const std::vector<std::optional<std::uint64_t>>& decimal_sum_bounds)
{
  auto const num_groups     = op.groups.size();
  auto const num_aggregates = op.expressions.size();
  auto const num_functions  = op.grouping_functions.size();
  D_ASSERT(op.types.size() == num_groups + num_aggregates + num_functions);
  auto const aggregates_begin = op.types.begin() + static_cast<std::ptrdiff_t>(num_groups);
  auto const functions_begin  = aggregates_begin + static_cast<std::ptrdiff_t>(num_aggregates);

  duckdb::vector<duckdb::LogicalType> aggregate_types(op.types.begin(), aggregates_begin);
  aggregate_types.push_back(duckdb::LogicalType::INTEGER);
  aggregate_types.insert(aggregate_types.end(), functions_begin, op.types.end());
  aggregate_types.insert(aggregate_types.end(), aggregates_begin, functions_begin);

  auto group_by = duckdb::make_uniq_base<sirius::op::sirius_physical_operator,
                                         sirius::op::sirius_physical_grouped_aggregate>(
    sirius::from_duckdb_vec(aggregate_types),
    translate_expressions(std::move(op.expressions)),
    translate_expressions(std::move(op.groups)),
    std::move(op.grouping_sets),
    std::move(op.grouping_functions),
    op.estimated_cardinality,
    group_validity,
    op.distinct_validity,
    decimal_sum_bounds);
  group_by->children.push_back(std::move(child));

  duckdb::vector<std::unique_ptr<sirius::ast::node>> select_list;
  auto const select = [&](std::size_t column, std::size_t output) {
    select_list.push_back(std::make_unique<sirius::ast::node>(sirius::ast::reference{
      static_cast<uint32_t>(column), sirius::from_duckdb(op.types[output])}));
  };
  for (std::size_t i = 0; i < num_groups; ++i) {
    select(i, i);
  }
  for (std::size_t i = 0; i < num_aggregates; ++i) {
    select(num_groups + 1 + num_functions + i, num_groups + i);
  }
  for (std::size_t i = 0; i < num_functions; ++i) {
    select(num_groups + 1 + i, num_groups + num_aggregates + i);
  }
  return push_projection(std::move(group_by),
                         sirius::from_duckdb_vec(op.types),
                         std::move(select_list),
                         op.estimated_cardinality);
}

/// Whether plan-time statistics may decide decimal and wide integer SUM widening
/// (sirius.operator_params.enable_decimal_sum_stats_bound); on without a Sirius context.
bool decimal_sum_stats_bound_enabled(duckdb::ClientContext& context)
{
  auto sirius_ctx = context.registered_state
                      ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                      : nullptr;
  return !sirius_ctx || duckdb::query_operator_options(context)->enable_decimal_sum_stats_bound;
}

}  // namespace

void sirius_physical_plan_generator::require_planned_schema(
  std::span<sirius::logical_type const> planned,
  duckdb::vector<duckdb::LogicalType> const& declared,
  std::string_view subject)
{
  if (planned.size() != declared.size()) {
    throw sirius::not_implemented_exception(
      "{}: the planned input has {} {} but the node declares {} (falling back to CPU)",
      subject,
      planned.size(),
      planned.size() == 1 ? "column" : "columns",
      declared.size());
  }
  for (duckdb::idx_t i = 0; i < declared.size(); i++) {
    if (planned[i] == sirius::from_duckdb(declared[i])) { continue; }
    throw sirius::not_implemented_exception(
      "{}: the planned input has {} for column {} but the node declares {} (falling back to CPU)",
      subject,
      planned[i].to_string(),
      i,
      sirius::from_duckdb(declared[i]).to_string());
  }
}

duckdb::unique_ptr<sirius::op::sirius_physical_operator>
sirius_physical_plan_generator::create_plan(duckdb::LogicalAggregate& op)
{
  D_ASSERT(op.children.size() == 1);

  // Reject nested GROUP BY keys before extract_aggregate_expressions rewrites
  // groups into bare references (which lose the name needed for the error).
  for (auto const& group : op.groups) {
    reject_nested_column_operation(*group, "GROUP BY");
  }

  bool const has_grouping_sets = op.grouping_sets.size() > 1 || !op.grouping_functions.empty();
  if (has_grouping_sets && op.groups.empty()) {
    throw duckdb::NotImplementedException(
      "Grouping sets without GROUP BY keys are not supported in GPU aggregates");
  }

  inline_shared_sort_keys(op);
  for (auto& expression : op.expressions) {
    decode_row_selector(context, expression);
  }

  // Validate FILTER lowering before child planning; DISTINCT remains supported only in COUNT.
  for (auto const& expression : op.expressions) {
    auto const& aggregate = expression->Cast<duckdb::BoundAggregateExpression>();
    if (aggregate.GetFilter()) { throw_if_aggregate_filter_unsupported(aggregate); }
    auto const id =
      sirius::from_duckdb_aggregate_name(aggregate.Function().GetName().GetIdentifierName());
    if (id == sirius::aggregate_id::list && has_grouping_sets) {
      throw duckdb::NotImplementedException(
        "list() with grouping sets is not supported on the GPU (falling back to CPU)");
    }
    if (id == sirius::aggregate_id::list && aggregate.GetChildren().size() == 1 &&
        aggregate.GetChildren()[0]->GetReturnType().IsNested()) {
      throw duckdb::NotImplementedException(
        "list() over nested values is not supported on the GPU (falling back to CPU)");
    }
    if (!aggregate.IsDistinct()) { continue; }
    if (id != sirius::aggregate_id::count) {
      throw duckdb::NotImplementedException(op.groups.empty()
                                              ? "DISTINCT in ungrouped aggregates other than "
                                                "COUNT not supported in GPU"
                                              : "DISTINCT in grouped aggregates other than "
                                                "COUNT not supported in GPU");
    }
    if (op.groups.empty() && (aggregate.GetChildren().size() != 1 ||
                              aggregate.GetChildren()[0]->GetReturnType().IsNested())) {
      throw duckdb::NotImplementedException(
        "Ungrouped COUNT(DISTINCT) on a nested or multi-column input not supported in GPU");
    }
  }

  // A FIRST's ORDER BY and FILTER run only grouped.
  std::string const counts_as_first =
    "; an ordered last(), an ordered or collated any_value(), arg_min(), arg_max() and their "
    "aliases, mode(), and a collated min() or max() count as first(): ";
  for (auto const& expression : op.expressions) {
    auto const& aggregate = expression->Cast<duckdb::BoundAggregateExpression>();
    if (!is_first(aggregate)) { continue; }
    // The selector returns the row's value, where DuckDB returns the aggregate's state.
    if ((aggregate.GetOrderBys() || aggregate.GetFilter()) &&
        aggregate.StateExportMode() == duckdb::AggregateStateExportMode::STATE_EXPORT) {
      throw duckdb::NotImplementedException(
        "first() with an ORDER BY or FILTER and EXPORT_STATE is not supported on the GPU (falling "
        "back to CPU): " +
        aggregate.ToString());
    }
    if (auto const& order = aggregate.GetOrderBys()) {
      if (op.groups.empty()) {
        throw duckdb::NotImplementedException(
          "first() with an ORDER BY clause and no GROUP BY is not supported on the GPU (falling "
          "back to CPU)" +
          counts_as_first + aggregate.ToString());
      }
      for (auto const& key : order->orders) {
        reject_nested_column_operation(*key.expression, "an aggregate ORDER BY");
        // Until #2598 is fixed: the GPU lower() and upper() map some characters differently from
        // DuckDB's, so they can rank rows differently.
        if (reads_case_mapping(*key.expression, *op.children[0])) {
          throw duckdb::NotImplementedException(
            "first() with a NOCASE-collated, lower() or upper() ORDER BY key is not supported on "
            "the GPU (falling back to CPU)" +
            counts_as_first + aggregate.ToString());
        }
      }
    }
    if (aggregate.GetFilter() && op.groups.empty()) {
      throw duckdb::NotImplementedException(
        "first() with a FILTER clause and no GROUP BY is not supported on the GPU (falling back "
        "to CPU)" +
        counts_as_first + aggregate.ToString());
    }
    // One carried row per key answers one grouping set, and the set expansion copies no carried
    // columns.
    if (has_grouping_sets) {
      throw duckdb::NotImplementedException(
        "grouped FIRST is not supported over several grouping sets or beside a grouping function "
        "(falling back to CPU)" +
        counts_as_first + aggregate.ToString());
    }
  }

  if (auto fused = try_plan_dense_count_join(op)) { return fused; }

  // Resolved before the child is planned: planning moves expressions out of the logical subtree.
  auto const decimal_sum_bounds = decimal_sum_stats_bound_enabled(context)
                                    ? resolve_sum_input_bounds(context, op)
                                    : std::vector<std::optional<std::uint64_t>>{};

  auto plan = create_plan(*op.children[0]);

  plan = extract_aggregate_expressions(
    context, std::move(plan), op.expressions, op.groups, op.grouping_sets);
  bool can_use_simple_aggregation = true;
  for (auto& expression : op.expressions) {
    auto& aggregate = expression->Cast<duckdb::BoundAggregateExpression>();
    if (!aggregate.Function().HasStateClusterUpdateCallback()) {
      // unsupported aggregate for simple aggregation: use hash aggregation
      can_use_simple_aggregation = false;
      break;
    }
  }

  // Check if all groups are valid
  if (op.group_stats.empty()) { op.group_stats.resize(op.groups.size()); }
  auto group_validity = duckdb::TupleDataValidityType::CANNOT_HAVE_NULL_VALUES;
  for (const auto& stats : op.group_stats) {
    if (stats && !stats->CanHaveNull()) { continue; }
    group_validity = duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES;
    break;
  }

  if (op.groups.empty() && op.grouping_sets.size() <= 1) {
    // Sirius reductions do not depend on DuckDB's optional cluster-update callback.
    auto group_by = duckdb::make_uniq_base<sirius::op::sirius_physical_operator,
                                           sirius::op::sirius_physical_ungrouped_aggregate>(
      sirius::from_duckdb_vec(op.types),
      translate_expressions(std::move(op.expressions)),
      op.estimated_cardinality,
      op.distinct_validity,
      decimal_sum_bounds);
    group_by->children.push_back(std::move(plan));
    return group_by;
  }

  if (has_grouping_sets) {
    return plan_grouping_sets_aggregate(op, std::move(plan), group_validity, decimal_sum_bounds);
  }

  // groups! create a GROUP BY aggregator
  // use a partitioned or perfect hash aggregate if possible
  duckdb::vector<duckdb::column_t> partition_columns;
  duckdb::vector<std::size_t> required_bits;
  if (can_use_simple_aggregation &&
      can_use_partitioned_aggregate(context, op, *plan, partition_columns)) {
    auto group_by = duckdb::make_uniq_base<sirius::op::sirius_physical_operator,
                                           sirius::op::sirius_physical_grouped_aggregate>(
      sirius::from_duckdb_vec(op.types),
      translate_expressions(std::move(op.expressions)),
      translate_expressions(std::move(op.groups)),
      std::move(op.grouping_sets),
      std::move(op.grouping_functions),
      op.estimated_cardinality,
      group_validity,
      op.distinct_validity,
      decimal_sum_bounds);
    group_by->children.push_back(std::move(plan));
    return group_by;
  }

  if (can_use_perfect_hash_aggregate(context, op, required_bits)) {
    auto group_by = duckdb::make_uniq_base<sirius::op::sirius_physical_operator,
                                           sirius::op::sirius_physical_grouped_aggregate>(
      sirius::from_duckdb_vec(op.types),
      translate_expressions(std::move(op.expressions)),
      translate_expressions(std::move(op.groups)),
      std::move(op.grouping_sets),
      std::move(op.grouping_functions),
      op.estimated_cardinality,
      group_validity,
      op.distinct_validity,
      decimal_sum_bounds);
    group_by->children.push_back(std::move(plan));
    return group_by;
  }

  auto group_by = duckdb::make_uniq_base<sirius::op::sirius_physical_operator,
                                         sirius::op::sirius_physical_grouped_aggregate>(
    sirius::from_duckdb_vec(op.types),
    translate_expressions(std::move(op.expressions)),
    translate_expressions(std::move(op.groups)),
    std::move(op.grouping_sets),
    std::move(op.grouping_functions),
    op.estimated_cardinality,
    group_validity,
    op.distinct_validity,
    decimal_sum_bounds);
  group_by->children.push_back(std::move(plan));
  return group_by;
}

}  // namespace sirius::planner
