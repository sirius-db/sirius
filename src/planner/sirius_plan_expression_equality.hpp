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

#pragma once

#include "duckdb/common/types.hpp"
#include "duckdb/parser/expression_map.hpp"
#include "duckdb/planner/expression.hpp"

#include <absl/functional/function_ref.h>

#include <concepts>
#include <cstddef>
#include <optional>
#include <ranges>
#include <unordered_map>
#include <vector>

namespace duckdb {
class ClientContext;
}  // namespace duckdb

namespace sirius::planner::flat {

/**
 * @brief Visit every expression attached to a lambda node that
 *        @c duckdb::ExpressionIterator::EnumerateChildren skips.
 *
 * Inspects a @c duckdb::BoundLambdaExpression body and its captures, or the bind-data body of a
 * @c duckdb::BoundFunctionExpression holding a @c duckdb::LambdaFunctionData.
 *
 * @param expression Bound expression to inspect for hidden lambda children.
 * @param visit      Callback invoked on each hidden child; returning @c false stops traversal.
 * @return @c true if every visited lambda child returned @c true (or none existed); @c false as
 *         soon as @p visit returns @c false.
 */
[[nodiscard]] bool visit_lambda_children(duckdb::Expression const& expression,
                                         absl::FunctionRef<bool(duckdb::Expression const&)> visit);

/**
 * @brief Visit every hidden child expression skipped by
 *        @c duckdb::ExpressionIterator::EnumerateChildren.
 *
 * Visits lambda bodies and captures via @c visit_lambda_children and optional scan filter inner
 * expressions via @c duckdb::ExpressionFilter::GetOptionalFilterChild.
 *
 * @param expression Bound expression to inspect for hidden children.
 * @param visit      Callback invoked on each hidden child; returning @c false stops traversal.
 * @return @c true if every visited hidden child returned @c true (or none existed); @c false as
 *         soon as @p visit returns @c false.
 */
[[nodiscard]] bool visit_hidden_children(duckdb::Expression const& expression,
                                         absl::FunctionRef<bool(duckdb::Expression const&)> visit);

/**
 * @brief Determine whether @p expression can raise a runtime error when evaluated as written.
 *
 * Checks @c duckdb::Expression::CanThrow on @p expression and recursively inspects hidden children
 * skipped by @c duckdb::ExpressionIterator::EnumerateChildren (lambda bodies/captures and optional
 * scan filter inner expressions). Use for post-optimizer plans and expressions that will not pass
 * through @c duckdb::ExpressionRewriter again.
 */
[[nodiscard]] bool can_throw(duckdb::Expression const& expression);

/**
 * @brief Fail-closed exact comparison of two @c duckdb::LogicalType values.
 *
 * Requires agreement on every relevant parameter (including raw `STRUCT`/`UNION` field-name
 * spelling, `VARCHAR` collations, and `GEOMETRY` CRS metadata) and fails closed on extension,
 * internal, or unknown types.
 */
[[nodiscard]] bool same_exact_type(duckdb::LogicalType const& a, duckdb::LogicalType const& b);

/**
 * @brief Determine whether SQL equality (`=`) holds only for identical values of @p type.
 *
 * When @c true, one equal value may stand in for another under arbitrary deterministic expressions.
 * Returns @c false for floating point (`-0.0 = +0.0`), intervals (`1 month = 30 days`), `TIME_TZ`,
 * collated `VARCHAR`, and nested or extension types.
 */
[[nodiscard]] bool equality_is_identity(duckdb::LogicalType const& type);

/**
 * @brief Fail-closed structural equivalence for bound expressions.
 *
 * @c duckdb::Expression::Equals is designed for DuckDB internal deduplication rather than semantic
 * equivalence across planner rewrites: @c duckdb::Value equality treats ambiguous constants such
 * as `0.0` and `-0.0` (and any two `NaN` values) as equal even though dividing by `0.0` and `-0.0`
 * produces infinities of opposite sign; @c duckdb::BoundConjunctionExpression::Equals ignores
 * `AND` and `OR` operand order even when short-circuit evaluation makes `A OR B` and `B OR A`
 * differ in which rows raise an error; `STRUCT`/`UNION` field names compare case-insensitively
 * even though `CAST(... AS VARCHAR)` preserves field-name spelling; and private
 * @c duckdb::FunctionData::Equals overrides can compare embedded values or types loosely.
 *
 * Two expressions match only when all of the following hold:
 *  1. Both belong to the same allow-listed @c duckdb::ExpressionClass (`BOUND_COLUMN_REF`,
 *     `BOUND_REF`, `BOUND_LAMBDA_REF`, `BOUND_CONSTANT`, `BOUND_CONJUNCTION`, `BOUND_OPERATOR`,
 *     `BOUND_CASE`, `BOUND_LAMBDA`, or `BOUND_FUNCTION`), have the same @c duckdb::ExpressionType,
 *     and carry exact matching @c duckdb::LogicalType values (@c same_exact_type).
 *  2. Constants match bit- or field-exactly: `FLOAT`/`DOUBLE` reject `NaN` and compare IEEE-754
 *     bits (`+0.0` and `-0.0` never match); `INTERVAL` compares raw `(months, days, micros)` at
 *     every nesting depth; non-NULL `VARIANT` constants fail closed; NULL constants match when
 *     their exact types match; nested constants recurse element by element.
 *  3. If either expression satisfies @c can_throw, every @c duckdb::BoundConjunctionExpression
 *     matches children in identical positional order; otherwise safe conjunctions match children
 *     as an unordered multiset.
 *  4. @c duckdb::BoundFunctionExpression nodes match exact function identity (scope, callbacks,
 *     exact types), child expressions, and only explicitly vetted @c duckdb::FunctionData bind
 *     info. Any unknown class or unvetted non-null bind info fails closed.
 */
[[nodiscard]] bool same_expression(duckdb::Expression const& a, duckdb::Expression const& b);

/**
 * @brief Equality predicate for @c exact_expression_map.
 *
 * Matches identical objects by address (so non-reflexive keys such as `NaN` and opaque casts stay
 * valid map keys) and distinct objects by @c same_expression.
 */
struct same_expression_or_identity {
  [[nodiscard]] bool operator()(duckdb::const_reference<duckdb::Expression> lhs,
                                duckdb::const_reference<duckdb::Expression> rhs) const
  {
    return &lhs.get() == &rhs.get() || same_expression(lhs.get(), rhs.get());
  }
};

/**
 * @brief Hash map keyed by borrowed @c duckdb::Expression references using DuckDB's
 *        @c ExpressionHashFunction (which combines conjunction children with XOR) and
 *        @c same_expression_or_identity.
 *
 * Keys must outlive their entries (or until @c clear is called).
 */
template <typename T>
using exact_expression_map = std::unordered_map<duckdb::const_reference<duckdb::Expression>,
                                                T,
                                                duckdb::ExpressionHashFunction<duckdb::Expression>,
                                                same_expression_or_identity>;

/**
 * @brief Determine whether @p a and @p b are equivalent predicates under @c same_expression or as
 *        canonical built-in comparisons (same direction or flipped, such as `x < y` and `y > x`)
 *        validated against @p context's host system catalog.
 */
[[nodiscard]] bool same_predicate(duckdb::ClientContext& context,
                                  duckdb::Expression const& a,
                                  duckdb::Expression const& b);

namespace detail {

/**
 * @brief Pair each element of @p subset with a distinct matching element of @p superset under
 *        @p matches.
 *
 * @return A mask parallel to @p superset marking paired entries, or @c std::nullopt if any element
 *         of @p subset has no distinct match.
 */
template <std::ranges::forward_range Subset, std::ranges::forward_range Superset, class Pred>
  requires std::predicate<Pred const&,
                          std::ranges::range_reference_t<Subset const>,
                          std::ranges::range_reference_t<Superset const>>
[[nodiscard]] std::optional<std::vector<bool>> pair_one_to_one(Subset const& subset,
                                                               Superset const& superset,
                                                               Pred const& matches)
{
  std::vector<bool> paired(std::ranges::distance(superset), false);
  for (auto const& element : subset) {
    bool found    = false;
    std::size_t i = 0;
    for (auto const& candidate : superset) {
      if (!paired[i] && matches(element, candidate)) {
        paired[i] = true;
        found     = true;
        break;
      }
      ++i;
    }
    if (!found) { return std::nullopt; }
  }
  return paired;
}

}  // namespace detail

/// Forward range whose elements dereference to a @c duckdb::Expression.
template <class R>
concept expression_pointer_range =
  std::ranges::forward_range<R const> && requires(std::ranges::range_reference_t<R const> element) {
    { *element } -> std::convertible_to<duckdb::Expression const&>;
  };

/**
 * @brief Pair each condition of @p subset with a distinct equivalent condition of @p superset under
 *        @c same_predicate.
 *
 * @return A mask parallel to @p superset (`true` for paired, `false` for added conditions), or
 *         @c std::nullopt if any condition in @p subset has no pair.
 */
template <expression_pointer_range Subset, expression_pointer_range Superset>
[[nodiscard]] std::optional<std::vector<bool>> match_predicates(duckdb::ClientContext& context,
                                                                Subset const& subset,
                                                                Superset const& superset)
{
  return detail::pair_one_to_one(subset, superset, [&context](auto const& a, auto const& b) {
    return same_predicate(context, *a, *b);
  });
}

/**
 * @brief Determine whether @p a and @p b have the same length and pair up one to one under
 *        @c same_predicate.
 */
template <expression_pointer_range A, expression_pointer_range B>
[[nodiscard]] bool same_predicates(duckdb::ClientContext& context, A const& a, B const& b)
{
  return std::ranges::distance(a) == std::ranges::distance(b) &&
         match_predicates(context, a, b).has_value();
}

}  // namespace sirius::planner::flat
