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

#pragma once

// sirius
#include "expression/ast/node.hpp"
#include "expression/function_id.hpp"
#include "helper/logical_type.hpp"

// duckdb
#include <duckdb/common/types.hpp>

// standard library
#include <algorithm>
#include <array>
#include <type_traits>

// Internal AST capability lists shared by the evaluator, translator, and planning code.
// Keeping them here avoids exposing DuckDB types through expression_evaluator.hpp.

namespace sirius {

/// CAST return types that are currently safe to lower into a cuDF AST.
inline constexpr std::array<duckdb::LogicalTypeId, 3> supported_ast_cast_types{
  {duckdb::LogicalTypeId::UBIGINT, duckdb::LogicalTypeId::BIGINT, duckdb::LogicalTypeId::DOUBLE}};

/// Sirius-typed mirror of supported_ast_cast_types — same set of CAST target
/// types as above, expressed via sirius::type_id for native AST consumers.
inline constexpr std::array<sirius::type_id, 3> supported_ast_cast_types_native{
  {sirius::type_id::UBIGINT, sirius::type_id::BIGINT, sirius::type_id::DOUBLE}};

/// Only casts whose SQL semantics match one cuDF AST operation may be fused. Integer targets
/// require materialization unless every source value fits: the AST truncates floating inputs
/// and wraps out-of-range values, bypassing rounding and CAST/TRY_CAST range checks.
[[nodiscard]] inline bool ast_supports_cast(logical_type const& source, logical_type const& target)
{
  if (target.id() == type_id::DOUBLE) { return true; }
  if (target.id() != type_id::BIGINT && target.id() != type_id::UBIGINT) { return false; }
  switch (source.id()) {
    case type_id::BOOLEAN:
    case type_id::UTINYINT:
    case type_id::USMALLINT:
    case type_id::UINTEGER: return true;
    case type_id::TINYINT:
    case type_id::SMALLINT:
    case type_id::INTEGER:
    case type_id::BIGINT: return target.id() == type_id::BIGINT;
    case type_id::UBIGINT: return target.id() == type_id::UBIGINT;
    default: return false;
  }
}

/// Whether @p call's result or any argument is DECIMAL or HUGEINT. cuDF AST does not enforce
/// DuckDB's result width and scale for these, so such a function is materialized.
[[nodiscard]] inline bool has_fixed_point_operand(ast::function_call const& call)
{
  return call.return_type().has_fixed_point_carrier() ||
         std::ranges::any_of(call.arguments(), [](auto const& arg) {
           return arg->return_type().has_fixed_point_carrier();
         });
}

/// Whether @p type is an 8- or 16-bit integer, which C++ integral promotion widens to INT32.
[[nodiscard]] inline bool is_promoted_integer_type(logical_type const& type)
{
  switch (type.id()) {
    case type_id::TINYINT:
    case type_id::SMALLINT:
    case type_id::UTINYINT:
    case type_id::USMALLINT: return true;
    default: return false;
  }
}

/// Whether @p call's result or any argument is an 8- or 16-bit integer. cuDF AST arithmetic
/// follows C++ integral promotion and returns INT32 for such operands, which matches neither the
/// declared type nor a sibling operand of that type, so such a function is materialized. There,
/// + - * check that the result fits the declared type.
[[nodiscard]] inline bool has_promoted_integer_operand(ast::function_call const& call)
{
  return is_promoted_integer_type(call.return_type()) ||
         std::ranges::any_of(call.arguments(), [](auto const& arg) {
           return is_promoted_integer_type(arg->return_type());
         });
}

/// Integer +, - and * require overflow checks. Neither a fused evaluator AST nor a
/// standalone reader/join AST can perform them. HUGEINT uses the fixed-point guard above.
[[nodiscard]] inline bool needs_checked_arithmetic(ast::function_call const& call)
{
  auto const op = call.function();
  if (op != function_id::add && op != function_id::sub && op != function_id::mul) { return false; }
  auto const id = call.return_type().id();
  return is_promoted_integer_type(call.return_type()) || id == type_id::INTEGER ||
         id == type_id::UINTEGER || id == type_id::BIGINT || id == type_id::UBIGINT;
}

/// Whether // or % needs row checks before cuDF can execute it. A nonzero constant other than
/// -1 cannot divide by zero or overflow a signed minimum. Fixed-point constants are conservatively
/// admitted only when positive; their arithmetic still materializes to preserve SQL width/scale.
[[nodiscard]] inline bool division_requires_check(ast::function_call const& call)
{
  if (call.function() != function_id::int_div && call.function() != function_id::mod) {
    return false;
  }
  auto const& divisor = *call.arguments()[1];
  if (!divisor.holds<ast::constant>()) { return true; }
  auto const safe = std::visit(
    []<typename T>(T const& v) {
      if constexpr (std::is_arithmetic_v<T>) {
        return v != 0 && (!std::is_signed_v<T> || v != static_cast<T>(-1));
      } else if constexpr (std::is_same_v<T, decimal32> || std::is_same_v<T, decimal64> ||
                           std::is_same_v<T, decimal128>) {
        return v.value > 0;
      } else {
        return false;
      }
    },
    divisor.get<ast::constant>().payload);
  return !safe;
}

/// BOUND_FUNCTION names that are currently safe to lower into a cuDF AST.
inline constexpr std::array<function_id, 6> supported_ast_functions{function_id::add,
                                                                    function_id::sub,
                                                                    function_id::mul,
                                                                    function_id::div,
                                                                    function_id::int_div,
                                                                    function_id::mod};

/// Shared by the evaluator, operation counter and standalone translator. Checked operations
/// must materialize so a join or pushed-down predicate cannot bypass their runtime guards.
[[nodiscard]] inline bool ast_supports_function(ast::function_call const& call)
{
  return !call.date_operation().has_value() && !has_fixed_point_operand(call) &&
         !has_promoted_integer_operand(call) && !needs_checked_arithmetic(call) &&
         !division_requires_check(call) &&
         std::find(supported_ast_functions.begin(),
                   supported_ast_functions.end(),
                   call.function()) != supported_ast_functions.end();
}

}  // namespace sirius
