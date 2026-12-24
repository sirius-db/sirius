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

#include "duckdb/catalog/catalog.hpp"
#include "duckdb/catalog/catalog_entry/scalar_function_catalog_entry.hpp"
#include "duckdb/catalog/catalog_entry/schema_catalog_entry.hpp"
#include "duckdb/catalog/catalog_transaction.hpp"
#include "duckdb/common/types/geometry_crs.hpp"
#include "duckdb/common/types/interval.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/common/value_operations/value_operations.hpp"
#include "duckdb/function/cast/bound_cast_data.hpp"
#include "duckdb/function/lambda_functions.hpp"
#include "duckdb/function/scalar/comparison_functions.hpp"
#include "duckdb/function/scalar/generic_functions.hpp"
#include "duckdb/function/scalar/nested_functions.hpp"
#include "duckdb/function/scalar/operator_functions.hpp"
#include "duckdb/function/scalar/string_functions.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_between_expression.hpp"
#include "duckdb/planner/expression/bound_case_expression.hpp"
#include "duckdb/planner/expression/bound_cast_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_lambda_expression.hpp"
#include "duckdb/planner/expression/bound_lambdaref_expression.hpp"
#include "duckdb/planner/expression/bound_operator_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/filter/table_filter_functions.hpp"
#include "planner/sirius_plan_flat_tree.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <optional>
#include <string_view>
#include <type_traits>
#include <typeinfo>
#include <utility>

namespace sirius::planner::flat {

using duckdb::Expression;
using duckdb::ExpressionClass;
using duckdb::ExpressionType;
using duckdb::LogicalType;
using duckdb::unique_ptr;

namespace {

// Audited against pinned DuckDB v2.0.1. On a DuckDB submodule upgrade, re-verify:
//  1. LogicalTypeInfo::EqualsInternal / ValueOperations::DistinctFrom for newly loosened types;
//  2. is_vetted_builtin_opaque_bind_data (file-local FunctionData::Equals allow-listed by Name);
//  3. same_bound_cast_info's nested/ENUM/VARIANT file-local BoundCastData fallback.

/**
 * @brief Compare two IEEE-754 floating-point values bit-exactly while rejecting any `NaN`.
 *
 * Uses @c std::bit_cast so `+0.0` matches `+0.0` and `-0.0` matches `-0.0`, while ambiguous
 * constants `+0.0` and `-0.0` never compare equal.
 *
 * @tparam Float Floating-point type (`float` or `double`).
 * @param lhs    First floating-point value.
 * @param rhs    Second floating-point value.
 * @return @c true if neither operand is `NaN` and their raw IEEE-754 bit patterns are identical;
 *         @c false otherwise.
 */
template <std::floating_point Float>
[[nodiscard]] bool same_exact_float(Float lhs, Float rhs) noexcept
{
  if (std::isnan(lhs) || std::isnan(rhs)) { return false; }
  using Bits =
    std::conditional_t<sizeof(Float) == sizeof(std::uint32_t), std::uint32_t, std::uint64_t>;
  static_assert(sizeof(Float) == sizeof(Bits));
  return std::bit_cast<Bits>(lhs) == std::bit_cast<Bits>(rhs);
}

/**
 * @brief Determine whether @p id is a plain scalar SQL type whose @c duckdb::LogicalType
 *        equality has no loose parameters and whose non-NULL
 *        @c duckdb::ValueOperations::DistinctFrom compares exact representations.
 *
 * Shared allow-list used by @c same_exact_type and @c same_exact_value so the two checks remain
 * synchronized.
 *
 * @param id DuckDB logical type identifier to classify.
 * @return @c true if @p id is a plain exact scalar type; @c false otherwise.
 */
[[nodiscard]] constexpr bool is_plain_exact_scalar_type(duckdb::LogicalTypeId id) noexcept
{
  using duckdb::LogicalTypeId;
  switch (id) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UHUGEINT:
    case LogicalTypeId::UUID:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIME_NS:
    case LogicalTypeId::TIME_TZ:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::TIMESTAMP_TZ_NS:
    case LogicalTypeId::CHAR:
    case LogicalTypeId::BLOB:
    case LogicalTypeId::BIT:
    case LogicalTypeId::BIGNUM: return true;
    default: return false;
  }
}

/**
 * @brief Perform a fail-closed exact comparison of two constant @c duckdb::Value objects.
 *
 * Requires @c same_exact_type on the value types first. Compares floating-point values via
 * @c same_exact_float (rejecting `NaN` and separating `+0.0` from `-0.0`), intervals via
 * @c duckdb::interval_t::SameFields, nested values recursively element by element, and allow-listed
 * scalar values via @c duckdb::ValueOperations::DistinctFrom. Non-NULL `VARIANT` constants and
 * unrecognized types fail closed.
 *
 * @param a First constant value to compare.
 * @param b Second constant value to compare.
 * @return @c true if @p a and @p b have exact matching types and bit- or field-identical values;
 *         @c false otherwise.
 */
[[nodiscard]] bool same_exact_value(duckdb::Value const& a, duckdb::Value const& b)
{
  if (!same_exact_type(a.type(), b.type())) { return false; }
  if (a.IsNull() || b.IsNull()) { return a.IsNull() == b.IsNull(); }

  using duckdb::LogicalTypeId;
  switch (a.type().id()) {
    case LogicalTypeId::FLOAT:
      return same_exact_float(a.GetValueUnsafe<float>(), b.GetValueUnsafe<float>());
    case LogicalTypeId::DOUBLE:
      return same_exact_float(a.GetValueUnsafe<double>(), b.GetValueUnsafe<double>());
    case LogicalTypeId::INTERVAL:
      return a.GetValueUnsafe<duckdb::interval_t>().SameFields(
        b.GetValueUnsafe<duckdb::interval_t>());
    case LogicalTypeId::VARIANT:
      // Fail closed for non-NULL VARIANT constants.
      return false;
    case LogicalTypeId::LIST:
      return a.type().HasParameters() && std::ranges::equal(duckdb::ListValue::GetChildren(a),
                                                            duckdb::ListValue::GetChildren(b),
                                                            same_exact_value);
    case LogicalTypeId::ARRAY:
      return a.type().HasParameters() && std::ranges::equal(duckdb::ArrayValue::GetChildren(a),
                                                            duckdb::ArrayValue::GetChildren(b),
                                                            same_exact_value);
    case LogicalTypeId::MAP:
      return a.type().HasParameters() && std::ranges::equal(duckdb::MapValue::GetChildren(a),
                                                            duckdb::MapValue::GetChildren(b),
                                                            same_exact_value);
    case LogicalTypeId::STRUCT:
    case LogicalTypeId::TUPLE:
    case LogicalTypeId::UNION:
      return a.type().HasParameters() && std::ranges::equal(duckdb::StructValue::GetChildren(a),
                                                            duckdb::StructValue::GetChildren(b),
                                                            same_exact_value);
    case LogicalTypeId::TYPE:
      return same_exact_type(duckdb::TypeValue::GetType(a), duckdb::TypeValue::GetType(b));
    case LogicalTypeId::DECIMAL:
    case LogicalTypeId::ENUM:
      return a.type().HasParameters() && !duckdb::ValueOperations::DistinctFrom(a, b);
    case LogicalTypeId::VARCHAR:
    case LogicalTypeId::GEOMETRY: return !duckdb::ValueOperations::DistinctFrom(a, b);
    default:
      return is_plain_exact_scalar_type(a.type().id()) &&
             !duckdb::ValueOperations::DistinctFrom(a, b);
  }
}

/**
 * @brief Root-level comparison context for one structural traversal in @c same_expression or
 *        @c same_predicate.
 *
 * Defers calling @c can_throw on @c root_a and @c root_b until a
 * @c duckdb::BoundConjunctionExpression is reached, then caches the result for the remainder of
 * the traversal.
 */
struct equality_context {
  Expression const& root_a;     ///< Root expression on the left-hand side of the comparison
  Expression const& root_b;     ///< Root expression on the right-hand side of the comparison
  std::optional<bool> ordered;  ///< Cached result of `can_throw(root_a) || can_throw(root_b)`

  /**
   * @brief Return whether conjunctions inside this comparison must match children in positional
   *        order.
   *
   * @return @c true if either @c root_a or @c root_b satisfies @c can_throw; @c false otherwise.
   */
  [[nodiscard]] bool require_ordered()
  {
    if (!ordered.has_value()) { ordered = can_throw(root_a) || can_throw(root_b); }
    return *ordered;
  }
};

[[nodiscard]] bool same_expression_impl(Expression const& a,
                                        Expression const& b,
                                        equality_context& ctx);

/**
 * @brief Compare two owned @c duckdb::Expression pointers structurally, treating two null pointers
 *        as equal.
 *
 * @param lhs First child expression pointer.
 * @param rhs Second child expression pointer.
 * @param ctx Root-level comparison context shared across the structural walk.
 * @return @c true if both pointers are null or both point to equivalent expressions under
 *         @c same_expression_impl; @c false otherwise.
 */
[[nodiscard]] bool same_child_ptr(unique_ptr<Expression> const& lhs,
                                  unique_ptr<Expression> const& rhs,
                                  equality_context& ctx)
{
  if (!lhs || !rhs) { return lhs == rhs; }
  return same_expression_impl(*lhs, *rhs, ctx);
}

/**
 * @brief Determine whether @p fn originates from DuckDB's built-in function scope.
 *
 * Accepts functions bound from the system catalog (`system.main`) as well as functions synthesized
 * directly by DuckDB helpers such as @c duckdb::TableFilter::ToExpression or
 * @c duckdb::BoundComparisonExpression::Create, which leave catalog and schema empty.
 *
 * @param fn Bound scalar function descriptor to inspect.
 * @return @c true if @p fn belongs to DuckDB's built-in scope; @c false otherwise.
 */
[[nodiscard]] bool is_builtin_scope(duckdb::BoundScalarFunction const& fn)
{
  auto const& catalog = fn.GetCatalogName().GetIdentifierName();
  auto const& schema  = fn.GetSchemaName().GetIdentifierName();
  return (catalog == "system" && schema == "main") || (catalog.empty() && schema.empty());
}

/**
 * @brief Determine whether @p a and @p b originate from the same catalog and schema scope.
 *
 * Treats `system.main` and empty synthetic built-in scope as equivalent via @c is_builtin_scope,
 * and requires exact catalog and schema name matches for all non-built-in functions.
 *
 * @param a First bound scalar function descriptor.
 * @param b Second bound scalar function descriptor.
 * @return @c true if @p a and @p b resolve within the same scope; @c false otherwise.
 */
[[nodiscard]] bool same_function_scope(duckdb::BoundScalarFunction const& a,
                                       duckdb::BoundScalarFunction const& b)
{
  if (is_builtin_scope(a) && is_builtin_scope(b)) { return true; }
  return a.GetCatalogName().GetIdentifierName() == b.GetCatalogName().GetIdentifierName() &&
         a.GetSchemaName().GetIdentifierName() == b.GetSchemaName().GetIdentifierName();
}

/**
 * @brief Determine whether @p fn is an allow-listed built-in scalar function whose file-local
 *        @c duckdb::FunctionData::Equals has been audited in the pinned DuckDB source.
 *
 * Each allow-listed function's bind data compares only primitive or exact fields (or a
 * `return_type` already checked via @c same_exact_type on @c duckdb::BoundScalarFunction).
 *
 * @param fn Bound scalar function descriptor to check.
 * @return @c true if @p fn is in built-in scope and appears in the audited allow-list; @c false
 *         otherwise.
 */
[[nodiscard]] bool is_vetted_builtin_opaque_bind_data(duckdb::BoundScalarFunction const& fn)
{
  if (!is_builtin_scope(fn)) { return false; }
  static constexpr std::array<std::string_view, 9> vetted_names{
    duckdb::OperatorAddFun::Name,
    duckdb::OperatorSubtractFun::Name,
    duckdb::OperatorMultiplyFun::Name,
    duckdb::OperatorModuloFun::Name,
    duckdb::DecimalDivisionFun::Name,
    duckdb::LikeFun::Name,
    duckdb::NotLikeFun::Name,
    duckdb::ConcatFun::Name,
    duckdb::ConcatOperatorFun::Name,
  };
  return std::ranges::find(vetted_names, std::string_view{fn.GetName().GetIdentifierName()}) !=
         vetted_names.end();
}

/**
 * @brief Compare two @c duckdb::scalar_function_t callbacks by exact function pointer target.
 *
 * @c duckdb::ScalarFunctionCallbacks::operator== omits the execution callback even though passes
 * such as @c duckdb::StatisticsPropagator (ASCII fast paths) and floating-point binders mutate it
 * in place. Stateful capturing functors fail closed because their captured state cannot be
 * inspected.
 *
 * @param a First scalar function execution callback.
 * @param b Second scalar function execution callback.
 * @return @c true if both callbacks are empty or wrap the same raw function pointer; @c false
 *         otherwise.
 */
[[nodiscard]] bool same_function_callback(duckdb::scalar_function_t const& a,
                                          duckdb::scalar_function_t const& b) noexcept
{
  if (!a && !b) { return true; }
  if (!a || !b || a.target_type() != b.target_type()) { return false; }
  using raw_fn_t       = void (*)(duckdb::DataChunk&, duckdb::ExpressionState&, duckdb::Vector&);
  auto const* const pa = a.target<raw_fn_t>();
  auto const* const pb = b.target<raw_fn_t>();
  return pa != nullptr && pb != nullptr && *pa == *pb;
}

/**
 * @brief Determine whether casts involving @p type may legally carry built-in file-local
 *        @c duckdb::BoundCastData uniquely determined by the already-verified cast types.
 *
 * @param type Source or target logical type of a @c duckdb::BoundCastExpression.
 * @return @c true if @p type is nested, @c duckdb::LogicalTypeId::ENUM, or
 *         @c duckdb::LogicalTypeId::VARIANT; @c false otherwise.
 */
[[nodiscard]] bool has_type_determined_opaque_cast_data(LogicalType const& type) noexcept
{
  auto const id = type.id();
  return type.IsNested() || id == duckdb::LogicalTypeId::ENUM ||
         id == duckdb::LogicalTypeId::VARIANT;
}

/**
 * @brief Policy governing whether file-local opaque @c duckdb::BoundCastData subclasses may be
 *        accepted by @c same_bound_cast_info.
 */
enum class opaque_cast_data_policy {
  /// Reject any @c duckdb::BoundCastData outside the public nested cast data types.
  forbid,
  /// Accept @c duckdb::FunctionStability::CONSISTENT opaque @c duckdb::BoundCastData only when
  /// @c duckdb::BoundCastInfo::HasStatisticsCallback holds (built-in casts inherit
  /// @c duckdb::CastStatistics::Propagate, whereas registered custom casts do not).
  require_statistics_callback,
  /// Like @c require_statistics_callback, and inside a nested cast container
  /// (@c duckdb::ListBoundCastData, @c duckdb::ArrayBoundCastData, @c duckdb::StructBoundCastData,
  /// @c duckdb::MapBoundCastData, @c duckdb::StructToMapBoundCastData) also accepts built-in
  /// `QuotedChildCastData` (the nested-to-`VARCHAR` child quoting wrapper, which omits a
  /// statistics callback).
  allow_nested_quoted_child,
};

/**
 * @brief Strictly compare two @c duckdb::BoundCastInfo objects, recursing into public nested
 *        @c duckdb::BoundCastData wrappers that @c duckdb::BoundCastInfo::Equals does not inspect.
 *
 * @param a             First bound cast descriptor.
 * @param b             Second bound cast descriptor.
 * @param opaque_policy Policy for file-local opaque @c duckdb::BoundCastData subclasses.
 * @param inside_nested @c true when recursing into a child cast held by a public nested
 *                      @c duckdb::BoundCastData container.
 * @return @c true if @p a and @p b have identical cast callbacks, stability, local-state flags,
 *         and nested cast metadata; @c false otherwise.
 */
[[nodiscard]] bool same_bound_cast_info(duckdb::BoundCastInfo const& a,
                                        duckdb::BoundCastInfo const& b,
                                        opaque_cast_data_policy opaque_policy,
                                        bool inside_nested = false)
{
  if (!a.Equals(b) || a.GetStability() != b.GetStability() ||
      a.HasInitLocalState() != b.HasInitLocalState()) {
    return false;
  }
  auto const* const cast_data_a = a.GetCastData().get();
  auto const* const cast_data_b = b.GetCastData().get();
  if (cast_data_a == nullptr && cast_data_b == nullptr) { return true; }
  if (cast_data_a == nullptr || cast_data_b == nullptr ||
      typeid(*cast_data_a) != typeid(*cast_data_b)) {
    return false;
  }

  auto const& data_type = typeid(*cast_data_a);
  if (data_type == typeid(duckdb::ListBoundCastData)) {
    auto const& list_a = cast_data_a->Cast<duckdb::ListBoundCastData>();
    auto const& list_b = cast_data_b->Cast<duckdb::ListBoundCastData>();
    return same_bound_cast_info(
      list_a.child_cast_info, list_b.child_cast_info, opaque_policy, true);
  }
  if (data_type == typeid(duckdb::ArrayBoundCastData)) {
    auto const& array_a = cast_data_a->Cast<duckdb::ArrayBoundCastData>();
    auto const& array_b = cast_data_b->Cast<duckdb::ArrayBoundCastData>();
    return same_bound_cast_info(
      array_a.child_cast_info, array_b.child_cast_info, opaque_policy, true);
  }
  if (data_type == typeid(duckdb::StructBoundCastData)) {
    auto const& struct_a = cast_data_a->Cast<duckdb::StructBoundCastData>();
    auto const& struct_b = cast_data_b->Cast<duckdb::StructBoundCastData>();
    return same_exact_type(struct_a.target, struct_b.target) &&
           struct_a.source_indexes == struct_b.source_indexes &&
           struct_a.target_indexes == struct_b.target_indexes &&
           struct_a.target_null_indexes == struct_b.target_null_indexes &&
           std::ranges::equal(struct_a.child_cast_info,
                              struct_b.child_cast_info,
                              [opaque_policy](auto const& lhs, auto const& rhs) {
                                return same_bound_cast_info(lhs, rhs, opaque_policy, true);
                              });
  }
  if (data_type == typeid(duckdb::MapBoundCastData)) {
    auto const& map_a = cast_data_a->Cast<duckdb::MapBoundCastData>();
    auto const& map_b = cast_data_b->Cast<duckdb::MapBoundCastData>();
    return same_bound_cast_info(map_a.key_cast, map_b.key_cast, opaque_policy, true) &&
           same_bound_cast_info(map_a.value_cast, map_b.value_cast, opaque_policy, true);
  }
  if (data_type == typeid(duckdb::StructToMapBoundCastData)) {
    auto const& map_a = cast_data_a->Cast<duckdb::StructToMapBoundCastData>();
    auto const& map_b = cast_data_b->Cast<duckdb::StructToMapBoundCastData>();
    return same_bound_cast_info(map_a.key_cast, map_b.key_cast, opaque_policy, true) &&
           std::ranges::equal(map_a.value_casts,
                              map_b.value_casts,
                              [opaque_policy](auto const& lhs, auto const& rhs) {
                                return same_bound_cast_info(lhs, rhs, opaque_policy, true);
                              });
  }
  // Built-in file-local BoundCastData subclasses for nested/ENUM/VARIANT casts (EnumBoundCastData,
  // UnionMemberBoundCastData, UnionImpossibleCastData, ToVariantCastData, VariantCastData) are
  // CONSISTENT and inherit CastStatistics::Propagate via CastFunctionSet::GetCastFunction.
  // QuotedChildCastData is constructed inside nested-to-VARCHAR casts without a statistics
  // callback. Registered custom casts without a statistics callback (including C-API casts) and
  // non-CONSISTENT casts fail closed.
  if (a.GetStability() != duckdb::FunctionStability::CONSISTENT) { return false; }
  switch (opaque_policy) {
    case opaque_cast_data_policy::forbid: return false;
    case opaque_cast_data_policy::require_statistics_callback: return a.HasStatisticsCallback();
    case opaque_cast_data_policy::allow_nested_quoted_child:
      return a.HasStatisticsCallback() || inside_nested;
  }
  return false;
}

/**
 * @brief Determine whether @p expr is a built-in @c duckdb::ConstantOrNullFun call carrying a
 *        non-NULL `BOOLEAN` constant.
 *
 * @c duckdb::StatisticsPropagator emits `constant_or_null(true/false, ...)` when folding
 * provably-true or provably-false nullable filters. All other return types and NULL values fail
 * closed because DuckDB's private `ConstantOrNullBindData::Equals` uses `Value::operator==`,
 * which compares ambiguous constants loosely and throws on NULL.
 *
 * @param expr Bound function expression to inspect.
 * @return @c true if @p expr is a built-in `constant_or_null` returning `BOOLEAN` with a non-NULL
 *         @c duckdb::BoundConstantExpression first argument; @c false otherwise.
 */
[[nodiscard]] bool is_vetted_boolean_constant_or_null(duckdb::BoundFunctionExpression const& expr)
{
  if (!is_builtin_scope(expr.Function()) ||
      expr.Function().GetName().GetIdentifierName() != duckdb::ConstantOrNullFun::Name ||
      expr.Function().GetReturnType().id() != duckdb::LogicalTypeId::BOOLEAN ||
      expr.GetChildren().empty() || expr.GetChildren()[0] == nullptr) {
    return false;
  }
  auto const& first_arg = *expr.GetChildren()[0];
  return first_arg.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT &&
         !first_arg.Cast<duckdb::BoundConstantExpression>().GetValue().IsNull();
}

/**
 * @brief Perform a fail-closed comparison of @c duckdb::BoundFunctionExpression::BindInfo on
 *        @p a and @p b.
 *
 * Verifies exact dynamic type equality before dispatching to vetted @c duckdb::FunctionData
 * handlers (casts, `BETWEEN`, optional filters, @c duckdb::ListLambdaBindData,
 * @c duckdb::VariableReturnBindData, non-NULL `BOOLEAN` @c duckdb::ConstantOrNullFun, and audited
 * built-in scalar functions). Any unvetted non-null bind info fails closed.
 *
 * @param a   First bound function expression.
 * @param b   Second bound function expression.
 * @param ctx Root-level comparison context shared across recursive child comparisons.
 * @return @c true if both expressions have null bind info or equivalent vetted bind info;
 *         @c false otherwise.
 */
[[nodiscard]] bool same_bind_info(duckdb::BoundFunctionExpression const& a,
                                  duckdb::BoundFunctionExpression const& b,
                                  equality_context& ctx)
{
  auto const* const info_a = a.BindInfo().get();
  auto const* const info_b = b.BindInfo().get();
  if (info_a == nullptr && info_b == nullptr) { return true; }
  if (info_a == nullptr || info_b == nullptr) { return false; }
  // DuckDB's FunctionData::Equals does not verify dynamic types before casting.
  if (typeid(*info_a) != typeid(*info_b)) { return false; }

  if (duckdb::BoundCastExpression::IsCast(a)) {
    if (!duckdb::BoundCastExpression::HasValidBindData(a) ||
        !duckdb::BoundCastExpression::HasValidBindData(b)) {
      return false;
    }
    auto const source_a      = duckdb::BoundCastExpression::SourceType(a);
    auto const& target_a     = duckdb::BoundCastExpression::TargetType(a);
    auto const& cast_a       = duckdb::BoundCastExpression::GetBoundCast(a);
    auto const& cast_b       = duckdb::BoundCastExpression::GetBoundCast(b);
    auto const opaque_policy = [&] {
      if (!cast_a.HasStatisticsCallback()) { return opaque_cast_data_policy::forbid; }
      if (source_a.IsNested() && target_a.id() == duckdb::LogicalTypeId::VARCHAR) {
        return opaque_cast_data_policy::allow_nested_quoted_child;
      }
      if (has_type_determined_opaque_cast_data(source_a) ||
          has_type_determined_opaque_cast_data(target_a)) {
        return opaque_cast_data_policy::require_statistics_callback;
      }
      return opaque_cast_data_policy::forbid;
    }();
    return duckdb::BoundCastExpression::IsTryCast(a) == duckdb::BoundCastExpression::IsTryCast(b) &&
           duckdb::BoundCastExpression::IsDefaultCast(a) ==
             duckdb::BoundCastExpression::IsDefaultCast(b) &&
           same_exact_type(source_a, duckdb::BoundCastExpression::SourceType(b)) &&
           same_exact_type(target_a, duckdb::BoundCastExpression::TargetType(b)) &&
           same_bound_cast_info(cast_a, cast_b, opaque_policy);
  }

  if (a.GetExpressionType() == ExpressionType::COMPARE_BETWEEN &&
      a.Function().GetName().GetIdentifierName() == duckdb::BetweenFun::Name) {
    return duckdb::BoundBetweenExpression::HasValidBindData(a) &&
           duckdb::BoundBetweenExpression::HasValidBindData(b) &&
           duckdb::BoundBetweenExpression::LowerInclusive(a) ==
             duckdb::BoundBetweenExpression::LowerInclusive(b) &&
           duckdb::BoundBetweenExpression::UpperInclusive(a) ==
             duckdb::BoundBetweenExpression::UpperInclusive(b);
  }

  auto const& info_type = typeid(*info_a);
  if (info_type == typeid(duckdb::OptionalFilterFunctionData)) {
    auto const& data_a = info_a->Cast<duckdb::OptionalFilterFunctionData>();
    auto const& data_b = info_b->Cast<duckdb::OptionalFilterFunctionData>();
    return same_child_ptr(data_a.child_filter_expr, data_b.child_filter_expr, ctx);
  }
  if (info_type == typeid(duckdb::SelectivityOptionalFilterFunctionData)) {
    auto const& data_a = info_a->Cast<duckdb::SelectivityOptionalFilterFunctionData>();
    auto const& data_b = info_b->Cast<duckdb::SelectivityOptionalFilterFunctionData>();
    return same_exact_float(data_a.selectivity_threshold, data_b.selectivity_threshold) &&
           data_a.n_vectors_to_check == data_b.n_vectors_to_check &&
           same_child_ptr(data_a.child_filter_expr, data_b.child_filter_expr, ctx);
  }
  if (info_type == typeid(duckdb::ListLambdaBindData)) {
    auto const& data_a = info_a->Cast<duckdb::ListLambdaBindData>();
    auto const& data_b = info_b->Cast<duckdb::ListLambdaBindData>();
    return same_exact_type(data_a.return_type, data_b.return_type) &&
           data_a.has_index == data_b.has_index && data_a.has_initial == data_b.has_initial &&
           same_child_ptr(data_a.lambda_expr, data_b.lambda_expr, ctx);
  }
  if (info_type == typeid(duckdb::VariableReturnBindData)) {
    // Exact typeid excludes subclasses such as StructDatePart::BindData that add uncompared fields.
    auto const& data_a = info_a->Cast<duckdb::VariableReturnBindData>();
    auto const& data_b = info_b->Cast<duckdb::VariableReturnBindData>();
    return same_exact_type(data_a.stype, data_b.stype);
  }
  if (is_vetted_boolean_constant_or_null(a) && is_vetted_boolean_constant_or_null(b)) {
    return info_a->Equals(*info_b);
  }
  if (is_vetted_builtin_opaque_bind_data(a.Function())) { return info_a->Equals(*info_b); }
  return false;
}

/**
 * @brief Compare two @c duckdb::BoundScalarFunction descriptors across every identity field.
 *
 * Covers fields that @c duckdb::BoundScalarFunction::operator== omits or compares loosely:
 * catalog/schema scope (@c same_function_scope), execution callback (@c same_function_callback),
 * select callback, function info, and exact return and argument types (@c same_exact_type).
 * Shared by @c same_bound_function and flipped-comparison matching in @c same_predicate.
 *
 * @param fn_a First bound scalar function descriptor.
 * @param fn_b Second bound scalar function descriptor.
 * @return @c true if @p fn_a and @p fn_b describe the exact same bound scalar function; @c false
 *         otherwise.
 */
[[nodiscard]] bool same_bound_scalar_function(duckdb::BoundScalarFunction const& fn_a,
                                              duckdb::BoundScalarFunction const& fn_b)
{
  return fn_a == fn_b && same_function_scope(fn_a, fn_b) &&
         same_function_callback(fn_a.GetFunctionCallback(), fn_b.GetFunctionCallback()) &&
         fn_a.GetSelectCallback() == fn_b.GetSelectCallback() &&
         fn_a.GetFunctionInfo() == fn_b.GetFunctionInfo() &&
         same_exact_type(fn_a.GetReturnType(), fn_b.GetReturnType()) &&
         std::ranges::equal(fn_a.GetArguments(), fn_b.GetArguments(), same_exact_type);
}

/**
 * @brief Compare two @c duckdb::BoundFunctionExpression nodes structurally.
 *
 * Checks function descriptor identity via @c same_bound_scalar_function, compares children
 * position by position via @c same_child_ptr, and vets bind info via @c same_bind_info.
 *
 * @param a   First bound function expression.
 * @param b   Second bound function expression.
 * @param ctx Root-level comparison context shared across the structural walk.
 * @return @c true if @p a and @p b invoke the exact same function on equivalent children with
 *         equivalent vetted bind info; @c false otherwise.
 */
[[nodiscard]] bool same_bound_function(duckdb::BoundFunctionExpression const& a,
                                       duckdb::BoundFunctionExpression const& b,
                                       equality_context& ctx)
{
  if (!same_bound_scalar_function(a.Function(), b.Function())) { return false; }
  auto const same_child = [&ctx](unique_ptr<Expression> const& lhs,
                                 unique_ptr<Expression> const& rhs) {
    return same_child_ptr(lhs, rhs, ctx);
  };
  return std::ranges::equal(a.GetChildren(), b.GetChildren(), same_child) &&
         same_bind_info(a, b, ctx);
}

/**
 * @brief Recursively compare @p a and @p b structurally across allow-listed bound expression
 *        classes.
 *
 * Enforces exact return-type agreement, exact constant equality, positional conjunction ordering
 * whenever @p ctx reports a throwing root expression (and unordered one-to-one pairing via
 * @c detail::pair_one_to_one otherwise), and fail-closed rejection of any non-allow-listed
 * @c duckdb::ExpressionClass.
 *
 * @param a   First bound expression node.
 * @param b   Second bound expression node.
 * @param ctx Root-level comparison context carrying the cached throwability decision.
 * @return @c true if @p a and @p b are structurally equivalent under the fail-closed rules;
 *         @c false otherwise.
 */
[[nodiscard]] bool same_expression_impl(Expression const& a,
                                        Expression const& b,
                                        equality_context& ctx)
{
  if (a.GetExpressionClass() != b.GetExpressionClass() ||
      a.GetExpressionType() != b.GetExpressionType() ||
      !same_exact_type(a.GetReturnType(), b.GetReturnType())) {
    return false;
  }

  auto const same_child = [&ctx](unique_ptr<Expression> const& lhs,
                                 unique_ptr<Expression> const& rhs) {
    return same_child_ptr(lhs, rhs, ctx);
  };

  switch (a.GetExpressionClass()) {
    case ExpressionClass::BOUND_COLUMN_REF: {
      auto const& col_a = a.Cast<duckdb::BoundColumnRefExpression>();
      auto const& col_b = b.Cast<duckdb::BoundColumnRefExpression>();
      return col_a.Binding() == col_b.Binding() && col_a.Depth() == col_b.Depth();
    }
    case ExpressionClass::BOUND_REF: {
      auto const& ref_a = a.Cast<duckdb::BoundReferenceExpression>();
      auto const& ref_b = b.Cast<duckdb::BoundReferenceExpression>();
      return ref_a.Index() == ref_b.Index();
    }
    case ExpressionClass::BOUND_LAMBDA_REF: {
      auto const& ref_a = a.Cast<duckdb::BoundLambdaRefExpression>();
      auto const& ref_b = b.Cast<duckdb::BoundLambdaRefExpression>();
      return ref_a.Binding() == ref_b.Binding() && ref_a.LambdaIndex() == ref_b.LambdaIndex() &&
             ref_a.Depth() == ref_b.Depth();
    }
    case ExpressionClass::BOUND_CONSTANT: {
      auto const& const_a = a.Cast<duckdb::BoundConstantExpression>();
      auto const& const_b = b.Cast<duckdb::BoundConstantExpression>();
      return same_exact_value(const_a.GetValue(), const_b.GetValue());
    }
    case ExpressionClass::BOUND_CONJUNCTION: {
      auto const& children_a = a.Cast<duckdb::BoundConjunctionExpression>().GetChildren();
      auto const& children_b = b.Cast<duckdb::BoundConjunctionExpression>().GetChildren();
      if (children_a.size() != children_b.size()) { return false; }
      if (ctx.require_ordered()) { return std::ranges::equal(children_a, children_b, same_child); }
      return detail::pair_one_to_one(children_a, children_b, same_child).has_value();
    }
    case ExpressionClass::BOUND_OPERATOR: {
      auto const& children_a = a.Cast<duckdb::BoundOperatorExpression>().GetChildren();
      auto const& children_b = b.Cast<duckdb::BoundOperatorExpression>().GetChildren();
      return std::ranges::equal(children_a, children_b, same_child);
    }
    case ExpressionClass::BOUND_CASE: {
      auto const& case_a = a.Cast<duckdb::BoundCaseExpression>();
      auto const& case_b = b.Cast<duckdb::BoundCaseExpression>();
      return same_child(case_a.ElseExpression(), case_b.ElseExpression()) &&
             std::ranges::equal(
               case_a.CaseChecks(), case_b.CaseChecks(), [&](auto const& ca, auto const& cb) {
                 return same_child(ca.when_expr, cb.when_expr) &&
                        same_child(ca.then_expr, cb.then_expr);
               });
    }
    case ExpressionClass::BOUND_LAMBDA: {
      auto const& lambda_a = a.Cast<duckdb::BoundLambdaExpression>();
      auto const& lambda_b = b.Cast<duckdb::BoundLambdaExpression>();
      return lambda_a.ParameterCount() == lambda_b.ParameterCount() &&
             same_child(lambda_a.LambdaExpr(), lambda_b.LambdaExpr()) &&
             std::ranges::equal(lambda_a.Captures(), lambda_b.Captures(), same_child);
    }
    case ExpressionClass::BOUND_FUNCTION:
      return same_bound_function(
        a.Cast<duckdb::BoundFunctionExpression>(), b.Cast<duckdb::BoundFunctionExpression>(), ctx);
    default: return false;
  }
}

/**
 * @brief Map a built-in comparison @c duckdb::ExpressionType to its system-catalog function name.
 *
 * @param type DuckDB expression type to classify.
 * @return Canonical system-catalog function name for @p type, or @c nullptr if @p type is not one
 *         of DuckDB's eight binary comparison operators.
 */
[[nodiscard]] constexpr char const* comparison_function_name(ExpressionType type) noexcept
{
  switch (type) {
    case ExpressionType::COMPARE_EQUAL: return duckdb::OperatorEqualFun::Name;
    case ExpressionType::COMPARE_NOTEQUAL: return duckdb::OperatorNotEqualFun::Name;
    case ExpressionType::COMPARE_LESSTHAN: return duckdb::OperatorLessThanFun::Name;
    case ExpressionType::COMPARE_LESSTHANOREQUALTO: return duckdb::OperatorLessThanEqualsFun::Name;
    case ExpressionType::COMPARE_GREATERTHAN: return duckdb::OperatorGreaterThanFun::Name;
    case ExpressionType::COMPARE_GREATERTHANOREQUALTO:
      return duckdb::OperatorGreaterThanEqualsFun::Name;
    case ExpressionType::COMPARE_DISTINCT_FROM: return duckdb::IsDistinctFromFun::Name;
    case ExpressionType::COMPARE_NOT_DISTINCT_FROM: return duckdb::IsNotDistinctFromFun::Name;
    default: return nullptr;
  }
}

/**
 * @brief Look up the host system catalog's canonical @c duckdb::BoundScalarFunction descriptor for
 *        comparison operator @p type with @p arguments.
 *
 * Queries `system.main` through a system @c duckdb::CatalogTransaction so the returned callbacks
 * are host-owned pointers rather than addresses from the loadable extension's hidden DuckDB copy.
 *
 * @param context   DuckDB client context whose host system catalog supplies the comparison.
 * @param type      Built-in comparison @c duckdb::ExpressionType.
 * @param arguments Exact two-element argument type list to match against the bound comparison.
 * @return Host-owned canonical @c duckdb::BoundScalarFunction descriptor, or @c std::nullopt if no
 *         two-parameter built-in overload exists in the host system catalog.
 */
[[nodiscard]] std::optional<duckdb::BoundScalarFunction> host_comparison_function(
  duckdb::ClientContext& context, ExpressionType type, duckdb::vector<LogicalType> arguments)
{
  char const* const name = comparison_function_name(type);
  if (name == nullptr || !context.db) { return std::nullopt; }
  auto& catalog = duckdb::Catalog::GetSystemCatalog(context);
  auto const tx = duckdb::CatalogTransaction::GetSystemTransaction(*context.db);
  auto schema   = catalog.GetSchema(tx, DEFAULT_SCHEMA, duckdb::OnEntryNotFound::RETURN_NULL);
  if (!schema) { return std::nullopt; }
  auto const entry = schema->GetEntry(tx, duckdb::CatalogType::SCALAR_FUNCTION_ENTRY, name);
  if (!entry || entry->type != duckdb::CatalogType::SCALAR_FUNCTION_ENTRY) { return std::nullopt; }
  auto const& overloads = entry->Cast<duckdb::ScalarFunctionCatalogEntry>().functions.functions;
  auto const canonical  = std::ranges::find_if(overloads, [](auto const& candidate) {
    if (!candidate) { return false; }
    auto const& params = candidate->GetSignature().GetParameters();
    return params.size() == 2 && !params[0].IsVariadic() && !params[1].IsVariadic() &&
           params[0].GetType().id() == duckdb::LogicalTypeId::ANY &&
           params[1].GetType().id() == duckdb::LogicalTypeId::ANY &&
           candidate->GetReturnType().id() == duckdb::LogicalTypeId::BOOLEAN;
  });
  if (canonical == overloads.end()) { return std::nullopt; }
  duckdb::BoundScalarFunction expected(*canonical);
  expected.GetArguments() = std::move(arguments);
  return expected;
}

/**
 * @brief Verify that @p expr carries two non-null children whose types match its bound comparison
 *        argument list (either `ANY` from synthetic creation or the exact child return types
 *        restored by plan deserialization).
 *
 * @param expr Bound comparison function expression to validate.
 * @return @c true if @p expr has two non-null children consistent with its bound argument types;
 *         @c false otherwise.
 */
[[nodiscard]] bool valid_comparison_arguments(duckdb::BoundFunctionExpression const& expr)
{
  auto const& args     = expr.Function().GetArguments();
  auto const& children = expr.GetChildren();
  if (args.size() != 2 || children.size() != 2 || !children[0] || !children[1]) { return false; }
  for (std::size_t i = 0; i < 2; ++i) {
    if (args[i].id() != duckdb::LogicalTypeId::ANY &&
        !same_exact_type(args[i], children[i]->GetReturnType())) {
      return false;
    }
  }
  return true;
}

/**
 * @brief Determine whether @p expr matches the canonical built-in comparison descriptor for
 *        @p type.
 *
 * Validates against the host system catalog first (@c host_comparison_function) so host-bound and
 * deserialized comparisons match in the loadable extension where the extension's hidden DuckDB copy
 * has distinct callback addresses. For synthetic empty-scope comparisons (such as those created by
 * @c duckdb::BoundComparisonExpression::Create inside @c sirius_plan_flat_tree.cpp's
 * `add_conditions`), also accepts the extension-local @c duckdb::BoundComparisonExpression::SetType
 * descriptor; catalog-qualified comparisons (`system.main` or user schemas) must match the host
 * system catalog's callbacks.
 *
 * @param context DuckDB client context whose host system catalog supplies canonical callbacks.
 * @param expr    Bound comparison function expression to validate.
 * @param type    Expected built-in comparison @c duckdb::ExpressionType.
 * @return @c true if @p expr invokes the canonical built-in comparison for @p type; @c false
 *         otherwise.
 */
[[nodiscard]] bool is_canonical_comparison(duckdb::ClientContext& context,
                                           duckdb::BoundFunctionExpression const& expr,
                                           ExpressionType type)
{
  auto const& fn   = expr.Function();
  auto const& args = fn.GetArguments();
  if (fn.GetName().empty() || !valid_comparison_arguments(expr)) { return false; }
  if (auto const host = host_comparison_function(context, type, args);
      host && same_bound_scalar_function(fn, *host)) {
    return true;
  }
  if (!fn.GetCatalogName().empty() || !fn.GetSchemaName().empty()) { return false; }
  duckdb::BoundFunctionExpression local(fn, {}, nullptr, true);
  duckdb::BoundComparisonExpression::SetType(local, type);
  local.FunctionMutable().GetArguments() = args;
  return same_bound_scalar_function(fn, local.Function());
}

}  // namespace

bool same_exact_type(LogicalType const& a, LogicalType const& b)
{
  using duckdb::LogicalTypeId;
  if (a.id() != b.id() || a.HasExtensionInfo() || b.HasExtensionInfo()) { return false; }
  // Reject non-SQL / internal types before calling LogicalType::operator== because
  // LegacyAggregateStateTypeInfo::EqualsInternal throws and UnboundTypeInfo uses loose equality.
  switch (a.id()) {
    case LogicalTypeId::INVALID:
    case LogicalTypeId::UNKNOWN:
    case LogicalTypeId::UNBOUND:
    case LogicalTypeId::LEGACY_AGGREGATE_STATE: return false;
    default: break;
  }
  if (!(a == b)) { return false; }

  switch (a.id()) {
    case LogicalTypeId::VARCHAR:
      return duckdb::StringType::GetCollation(a) == duckdb::StringType::GetCollation(b);
    case LogicalTypeId::GEOMETRY: {
      bool const has_crs_a = duckdb::GeoType::HasCRS(a);
      if (has_crs_a != duckdb::GeoType::HasCRS(b)) { return false; }
      if (!has_crs_a) { return true; }
      auto const& crs_a = duckdb::GeoType::GetCRS(a);
      auto const& crs_b = duckdb::GeoType::GetCRS(b);
      return crs_a.GetType() == crs_b.GetType() && crs_a.GetDefinition() == crs_b.GetDefinition() &&
             crs_a.GetIdentifier() == crs_b.GetIdentifier();
    }
    case LogicalTypeId::LIST:
    case LogicalTypeId::MAP:
      return !a.HasParameters() ||
             same_exact_type(duckdb::ListType::GetChildType(a), duckdb::ListType::GetChildType(b));
    case LogicalTypeId::ARRAY:
      return !a.HasParameters() ||
             (duckdb::ArrayType::GetSize(a) == duckdb::ArrayType::GetSize(b) &&
              same_exact_type(duckdb::ArrayType::GetChildType(a),
                              duckdb::ArrayType::GetChildType(b)));
    case LogicalTypeId::STRUCT:
    case LogicalTypeId::TUPLE:
    case LogicalTypeId::UNION:
      return !a.HasParameters() ||
             std::ranges::equal(duckdb::StructType::GetChildTypes(a),
                                duckdb::StructType::GetChildTypes(b),
                                [](auto const& lhs, auto const& rhs) {
                                  return lhs.first.GetIdentifierName() ==
                                           rhs.first.GetIdentifierName() &&
                                         same_exact_type(lhs.second, rhs.second);
                                });
    case LogicalTypeId::ANY:
      return !a.HasParameters() ||
             same_exact_type(duckdb::AnyType::GetTargetType(a), duckdb::AnyType::GetTargetType(b));
    case LogicalTypeId::FLOAT:
    case LogicalTypeId::DOUBLE:
    case LogicalTypeId::DECIMAL:
    case LogicalTypeId::INTERVAL:
    case LogicalTypeId::ENUM:
    case LogicalTypeId::VARIANT:
    case LogicalTypeId::SQLNULL:
    case LogicalTypeId::LAMBDA:
    case LogicalTypeId::INTEGER_LITERAL:
    case LogicalTypeId::STRING_LITERAL:
    case LogicalTypeId::TEMPLATE:
    case LogicalTypeId::TYPE: return true;
    default: return is_plain_exact_scalar_type(a.id());
  }
}

bool equality_is_identity(LogicalType const& type)
{
  using duckdb::LogicalTypeId;
  if (type.HasExtensionInfo()) { return false; }
  switch (type.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::UHUGEINT:
    case LogicalTypeId::DECIMAL:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::UUID:
    case LogicalTypeId::BLOB: return true;
    case LogicalTypeId::VARCHAR: return duckdb::StringType::GetCollation(type).empty();
    default: return false;
  }
}

bool same_expression(Expression const& a, Expression const& b)
{
  equality_context ctx{a, b};
  return same_expression_impl(a, b, ctx);
}

bool same_predicate(duckdb::ClientContext& context, Expression const& a, Expression const& b)
{
  using duckdb::BoundComparisonExpression;
  if (same_expression(a, b)) { return true; }
  if (!BoundComparisonExpression::IsComparison(a) || !BoundComparisonExpression::IsComparison(b) ||
      !same_exact_type(a.GetReturnType(), b.GetReturnType())) {
    return false;
  }
  bool const same_dir = b.GetExpressionType() == a.GetExpressionType();
  bool const flipped =
    b.GetExpressionType() == duckdb::FlipComparisonExpression(a.GetExpressionType());
  if (!same_dir && !flipped) { return false; }

  auto const& expr_a = a.Cast<duckdb::BoundFunctionExpression>();
  auto const& expr_b = b.Cast<duckdb::BoundFunctionExpression>();
  // Check cheap arity, child-type, bind-info, and operand structure before consulting the host
  // system catalog so mismatched pairs fail without catalog lookups or allocations.
  if (!valid_comparison_arguments(expr_a) || !valid_comparison_arguments(expr_b)) { return false; }

  equality_context ctx{a, b};
  if (!same_bind_info(expr_a, expr_b, ctx)) { return false; }
  bool const same_operands =
    same_dir && same_child_ptr(expr_a.GetChildren()[0], expr_b.GetChildren()[0], ctx) &&
    same_child_ptr(expr_a.GetChildren()[1], expr_b.GetChildren()[1], ctx);
  bool const flipped_operands =
    !same_operands && flipped &&
    same_child_ptr(expr_a.GetChildren()[0], expr_b.GetChildren()[1], ctx) &&
    same_child_ptr(expr_a.GetChildren()[1], expr_b.GetChildren()[0], ctx);
  if (!same_operands && !flipped_operands) { return false; }

  return is_canonical_comparison(context, expr_a, a.GetExpressionType()) &&
         is_canonical_comparison(context, expr_b, b.GetExpressionType());
}

}  // namespace sirius::planner::flat
