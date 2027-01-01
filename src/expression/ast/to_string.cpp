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

// Display text for every sirius::ast alternative, structurally matching DuckDB's
// Expression::ToString for the bound expression each alternative mirrors when its column
// references carry no alias (DuckDB EXPLAIN prints aliases; Sirius references have none).

// sirius
#include "expression/aggregate_id.hpp"
#include "expression/ast/node.hpp"
#include "expression/function_id.hpp"
#include "expression/join_condition.hpp"
#include "expression/value.hpp"
#include "helper/logical_type.hpp"
#include "helper/type_conversions.hpp"
#include "sirius/exception.hpp"

// duckdb
#include <duckdb/common/exception.hpp>
#include <duckdb/common/sql_identifier.hpp>
#include <duckdb/common/types.hpp>
#include <duckdb/common/types/value.hpp>

// standard library
#include <cassert>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace sirius::ast {

namespace {

/// Shared rendering of children and names.
struct text {
  /// A null child renders as `?` so a partially built tree still prints.
  static std::string of(std::unique_ptr<node> const& child)
  {
    return child ? child->to_string() : std::string{"?"};
  }

  static std::string join(std::vector<std::unique_ptr<node>> const& children,
                          std::size_t begin,
                          std::size_t end)
  {
    std::string result;
    for (std::size_t i = begin; i < end && i < children.size(); ++i) {
      if (i > begin) { result += ", "; }
      result += of(children[i]);
    }
    return result;
  }

  static std::string join(std::vector<std::unique_ptr<node>> const& children)
  {
    return join(children, 0, children.size());
  }

  /// DuckDB quotes function names that need it (keywords, upper case).
  static std::string identifier(std::string_view name)
  {
    return duckdb::SQLIdentifier::ToString(std::string{name});
  }

  /// Built-in operators ("+", "~~", "||") are named by symbols rather than identifiers.
  static bool is_operator(std::string_view name)
  {
    if (name.empty()) { return false; }
    char const c = name.front();
    return !((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_');
  }

  /// The name lookup throws for an id outside the enum; such an id renders as `?`.
  static std::optional<std::string_view> name(sirius::aggregate_id id)
  {
    try {
      return to_duckdb_aggregate_name(id);
    } catch (sirius::internal_exception const&) {
      return std::nullopt;
    }
  }

  /// The DuckDB type, or std::nullopt when Sirius's type has no DuckDB equivalent.
  static std::optional<duckdb::LogicalType> duckdb_type(sirius::logical_type const& t)
  {
    try {
      return sirius::to_duckdb(t);
    } catch (duckdb::InvalidInputException const&) {
      return std::nullopt;
    }
  }

  /// Sirius keeps no STRUCT field types, so a type containing one has no faithful DuckDB spelling.
  static bool contains_struct(sirius::logical_type const& t)
  {
    if (t.id() == sirius::type_id::STRUCT) { return true; }
    return t.has_child() && contains_struct(t.array_child());
  }

  static std::string type(sirius::logical_type const& t)
  {
    if (contains_struct(t)) { return t.to_string(); }
    auto const converted = duckdb_type(t);
    return converted ? converted->ToString() : t.to_string();
  }
};

}  // namespace

std::string reference::to_string() const { return "#" + std::to_string(column_index); }

std::string constant::to_string() const
{
  if (std::holds_alternative<sirius::null_value>(payload)) {
    if (text::contains_struct(return_type())) { return "NULL"; }
    auto const type = text::duckdb_type(return_type());
    return type ? duckdb::Value(*type).ToSQLString() : std::string{"NULL"};
  }
  try {
    return sirius::to_duckdb(payload, return_type()).ToSQLString();
  } catch (std::bad_variant_access const&) {
    return "?";
  } catch (sirius::not_implemented_exception const&) {
    return "?";
  } catch (duckdb::Exception const&) {
    return "?";
  }
}

std::string comparison::to_string() const
{
  return "(" + text::of(left) + " " + std::string{sirius::to_string(op)} + " " + text::of(right) +
         ")";
}

std::string conjunction::to_string() const
{
  std::string_view const separator = op == kind::op_and  ? " AND "
                                     : op == kind::op_or ? " OR "
                                                         : " ? ";
  std::string result               = "(";
  for (std::size_t i = 0; i < children.size(); ++i) {
    if (i > 0) { result += separator; }
    result += text::of(children[i]);
  }
  return result + ")";
}

std::string between::to_string() const
{
  auto const probe = text::of(input);
  if (lower_inclusive && upper_inclusive) {
    return "(" + probe + " BETWEEN " + text::of(lower) + " AND " + text::of(upper) + ")";
  }
  return "((" + probe + (lower_inclusive ? " >= " : " > ") + text::of(lower) + ") AND (" + probe +
         (upper_inclusive ? " <= " : " < ") + text::of(upper) + "))";
}

std::string case_expr::to_string() const
{
  // DuckDB's CaseExpression::ToString, including its double space after CASE.
  std::string result = "CASE ";
  for (auto const& check : cases) {
    result += " WHEN (" + text::of(check.when_) + ")";
    result += " THEN (" + text::of(check.then_) + ")";
  }
  result += " ELSE " + (else_ ? else_->to_string() : std::string{"NULL"});
  return result + " END";
}

std::string cast::to_string() const
{
  return (try_cast ? "TRY_CAST(" : "CAST(") + text::of(child) + " AS " + text::type(target_type) +
         ")";
}

std::string unary_op::to_string() const
{
  switch (op) {
    case kind::op_not: return "(NOT " + text::of(child) + ")";
    case kind::op_is_null: return "(" + text::of(child) + " IS NULL)";
    case kind::op_is_not_null: return "(" + text::of(child) + " IS NOT NULL)";
    case kind::op_try: return "TRY(" + text::of(child) + ")";
    case kind::invalid: break;
  }
  return "?";
}

std::string coalesce::to_string() const { return "COALESCE(" + text::join(children) + ")"; }

std::string in_list::to_string() const
{
  return "(" + text::of(probe) + (negated ? " NOT IN (" : " IN (") + text::join(values) + "))";
}

std::string function_call::to_string() const
{
  auto const& args = arguments();
  // The constructor rejects ids outside the enum, so the lookup cannot throw.
  std::string const name{to_duckdb_function_name(function())};
  if (text::is_operator(name)) {
    if (args.size() == 1) { return name + "(" + text::of(args[0]) + ")"; }
    if (args.size() == 2) {
      return "(" + text::of(args[0]) + " " + name + " " + text::of(args[1]) + ")";
    }
  }
  // The lambda body reads the list element as #0.
  if (function() == function_id::list_transform && args.size() == 2) {
    return text::identifier(name) + "(" + text::of(args[0]) + ", lambda #0: " + text::of(args[1]) +
           ")";
  }
  return text::identifier(name) + "(" + text::join(args) + ")";
}

std::string aggregate::to_string() const
{
  // ORDER BY keys trail the aggregate's own arguments, then the FILTER mask when filtered().
  auto const& args    = arguments();
  auto const& keys    = order();
  auto const trailing = keys.size() + (filtered() ? 1 : 0);
  assert(args.size() >= trailing);
  auto const own_args = args.size() - trailing;
  auto const name     = text::name(function());
  std::string result  = (name ? text::identifier(*name) : std::string{"?"}) + "(";
  if (distinct()) { result += "DISTINCT "; }
  result += text::join(args, 0, own_args);
  if (!keys.empty()) {
    result += " ORDER BY ";
    for (std::size_t i = 0; i < keys.size(); ++i) {
      if (i > 0) { result += ", "; }
      result += text::of(args[own_args + i]);
      result += keys[i].direction == sort_direction::ascending ? " ASC" : " DESC";
      result += keys[i].nulls == null_placement::first ? " NULLS FIRST" : " NULLS LAST";
    }
  }
  result += ")";
  if (filtered()) { result += " FILTER (WHERE " + text::of(args.back()) + ")"; }
  return result;
}

}  // namespace sirius::ast

namespace sirius {

std::string join_condition::to_string() const
{
  return ast::text::of(left) + " " + std::string{sirius::to_string(comparison)} + " " +
         ast::text::of(right);
}

}  // namespace sirius
