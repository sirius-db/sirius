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

#include "duckdb/common/identifier.hpp"
#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/planner/column_binding_map.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/logical_operator.hpp"

#include <absl/functional/function_ref.h>

#include <concepts>
#include <cstddef>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace duckdb {
class ClientContext;
class LogicalAggregate;
class LogicalGet;
}  // namespace duckdb

namespace sirius::op::scan {
struct bound_read_identity;
}  // namespace sirius::op::scan

/// A tree of inner joins, cross products, filters and projections over leaves is the product of
/// its leaves filtered by the conjunction of every predicate in it, whatever the join order.
/// Flattening puts a subtree into that form: its leaves, its predicates, and each output column
/// as an expression over leaf columns. Expressions name a leaf column canonically as
/// `ColumnBinding(leaf ordinal, column)`. A scan's column is its base-table column, so the same
/// column of two scans of one source has the same number, and two flattened subtrees whose leaves
/// read the same rows can be compared predicate by predicate.
///
/// An optional filter is a scan filter DuckDB adds only to prune (such as a sparse `OR`/`IN` filter
/// or a Top-N's dynamic filter): it is TRUE for every row its query branch needs, so it may remove
/// other rows. It does not define the rows a tree holds, so `flatten` keeps it on its leaf, apart
/// from the predicates. A pass that hands the rows one branch computed to another branch must check
/// that the other branch needs none of the rows they may have lost (`optional_filters_covered`).
namespace sirius::planner::flat {

enum class leaf_kind { scan, cte_ref, keys, opaque };

struct leaf {
  leaf_kind kind;
  duckdb::LogicalOperator* op;
  /// A scan's optional filters over its leaf columns, each still wrapped as optional
  std::vector<duckdb::unique_ptr<duckdb::Expression>> optional_filters;
};

struct flat_tree {
  std::vector<leaf> leaves;
  /// Output binding to its value over the leaf columns
  duckdb::column_binding_map_t<duckdb::unique_ptr<duckdb::Expression>> columns;
  /// The filters that define the tree's rows; optional filters are on the leaves
  std::vector<duckdb::unique_ptr<duckdb::Expression>> predicates;
};

/// Where a subquery gets the outer rows' distinct keys from. Set exactly one of the two kinds;
/// `flatten` then records the key relation it finds as a `keys` leaf.
///  - `cte`: a SEMI join against the distinct values of one column of a CTE, the form an inlined
///    dedup CTE takes in an optimized plan.
///  - `dedup_ref`: a SEMI join against a scan of the CTE `cte_index`, the form DuckDB's
///    delim-to-CTE rewrite produces before the optimizer runs. The keys leaf has that CTE's
///    columns.
struct key_source {
  bool cte       = false;
  bool dedup_ref = false;
  std::optional<std::size_t> leaf;
  std::optional<duckdb::TableIndex> cte_index;
  duckdb::idx_t cte_column = 0;
};

duckdb::unique_ptr<duckdb::Expression> column(duckdb::LogicalType const& type,
                                              duckdb::ColumnBinding binding);
bool is_column(duckdb::Expression const& expression);
duckdb::ColumnBinding binding_of(duckdb::Expression const& expression);
duckdb::ColumnBinding canonical(std::size_t leaf, duckdb::idx_t column);

/// @p expression over the tree's leaf columns, or null when it reads a column the tree does not
/// output or is volatile.
duckdb::unique_ptr<duckdb::Expression> resolve(duckdb::Expression const& expression,
                                               flat_tree const& tree);

/// A plain GROUP BY of its one group.
bool grouped_by_its_group(duckdb::LogicalAggregate const& aggregate);

/// The plain base-table column behind slot @p slot of the column ids of @p get, or nothing for a
/// virtual, nested or out-of-range column.
std::optional<duckdb::idx_t> base_column(duckdb::LogicalGet const& get, duckdb::idx_t slot);

/// Flatten @p op into @p tree. Operators other than inner joins, cross products, filters,
/// projections, scans and (with @p keys) the key source become opaque leaves. A scan's filters
/// become predicates, except its optional filters, which stay on its leaf. False when a predicate
/// or column cannot be expressed over the leaves.
bool flatten(duckdb::LogicalOperator& op, flat_tree& tree, key_source* keys);

/**
 * @brief Captured source identity of one @c duckdb::LogicalGet for comparing or grouping scans
 *        under @c same_source without recapturing bound read views.
 *
 * Produced by @c capture_scan_source from @c sirius::op::scan::capture_bound_read_view and used by
 * planner rewrite passes such as @c share_scans_with_scalar_subqueries to hash and group scans
 * reading the same source view in linear time.
 */
struct scan_source {
  duckdb::Identifier function_name;                    ///< Bound table function name
  duckdb::vector<duckdb::LogicalType> returned_types;  ///< Output column types of the scan
  duckdb::vector<duckdb::Identifier> names;            ///< Output column names of the scan
  std::shared_ptr<sirius::op::scan::bound_read_identity const>
    identity;                                            ///< Stable bound read identity and hash
  bool selector_evidence_required = false;               ///< Whether selector evidence is required
  std::optional<std::string> logical_selector_evidence;  ///< Evaluated logical selector evidence

  /**
   * @brief Return a hash derived from @c identity's read-view fingerprint.
   *
   * @return Hash value consistent with @c operator==.
   */
  [[nodiscard]] std::size_t hash() const noexcept;

  /**
   * @brief Compare two captured @c scan_source values under @c same_source semantics.
   *
   * Checks table function name, output types and names, bound read-view fingerprint, and
   * @c sirius::op::scan::same_selector equivalence.
   *
   * @param other Captured scan source to compare against.
   * @return True if both sources read the same view of the same underlying source.
   */
  [[nodiscard]] bool operator==(scan_source const& other) const;
};

/**
 * @brief Capture the @c scan_source identity of @p scan via
 *        @c sirius::op::scan::capture_bound_read_view.
 *
 * Returns @c std::nullopt when @p scan can never match any source under @c same_source: sampled
 * scans (@c TABLESAMPLE), unverified or uncapturable table functions, or connectors that require
 * logical selector evidence but produced none.
 *
 * @param context DuckDB client context of the query being planned.
 * @param scan    Logical table scan whose source identity is captured.
 * @return The captured @c scan_source, or @c std::nullopt if @p scan is ineligible or cannot be
 *         captured.
 */
[[nodiscard]] std::optional<scan_source> capture_scan_source(duckdb::ClientContext& context,
                                                             duckdb::LogicalGet const& scan);

/// Whether two scans read the same view of the same source, including what selects its rows (two
/// Iceberg snapshots of the same files are different sources; a sampled scan draws rows at random
/// and never matches).
bool same_source(duckdb::ClientContext& context,
                 duckdb::LogicalGet const& a,
                 duckdb::LogicalGet const& b);

/// Whether two leaves produce the same rows: scans of one view, or scans of one CTE.
bool same_rows(duckdb::ClientContext& context, leaf const& a, leaf const& b);

std::vector<duckdb::ColumnBinding> columns_read(duckdb::Expression const& expression);

/**
 * @brief Visit every expression attached to a lambda node that
 *        @c duckdb::ExpressionIterator::EnumerateChildren skips.
 *
 * Inspects a @c duckdb::BoundLambdaExpression body and its captures, or the bind-data body of a
 * @c duckdb::BoundFunctionExpression holding a @c duckdb::LambdaFunctionData. Used by @c can_throw
 * in @c sirius_plan_flat_tree.cpp and by @c sirius_plan_scalar_subquery_scan_sharing.cpp (when
 * charging expression-expansion budgets) so lambda bodies and captures are never missed by tree
 * walks.
 *
 * @param expression Bound expression to inspect for hidden lambda children.
 * @param visit      Callback invoked on each hidden child expression; returning @c false stops
 *                   traversal early.
 * @return @c true if every visited lambda child returned @c true (or @p expression has no hidden
 *         lambda children); @c false as soon as @p visit returns @c false.
 */
[[nodiscard]] bool visit_lambda_children(duckdb::Expression const& expression,
                                         absl::FunctionRef<bool(duckdb::Expression const&)> visit);

/**
 * @brief Determine whether @p a and @p b are structurally equivalent under the flat tree's
 *        fail-closed structural comparator.
 *
 * @c duckdb::Expression::Equals is designed for DuckDB internal deduplication rather than semantic
 * equivalence across planner rewrites: @c duckdb::Value equality treats ambiguous constants such
 * as `0.0` and `-0.0` (and any two `NaN` values) as equal even though dividing by `0.0` and `-0.0`
 * produces infinities of opposite sign; @c duckdb::BoundConjunctionExpression::Equals ignores
 * `AND` and `OR` operand order even when short-circuit evaluation makes `A OR B` and `B OR A`
 * differ in which rows raise an error; @c duckdb::LogicalTypeId::STRUCT and
 * @c duckdb::LogicalTypeId::UNION field names compare case-insensitively even though
 * `CAST(... AS VARCHAR)` preserves field-name spelling; and private
 * @c duckdb::FunctionData::Equals overrides can compare embedded values or types loosely.
 *
 * Every planner rewrite built on @c sirius::planner::flat -- scalar subquery scan sharing
 * (@c sirius_plan_scalar_subquery_scan_sharing.cpp), equal join sharing
 * (@c equal_join_sharing.cpp), subquery aggregate reuse (@c subquery_aggregate_reuse.cpp),
 * delim aggregate reuse (@c sirius_plan_delim_aggregate_reuse.cpp), and delim CTE rewrites
 * (@c delim_cte_rewrites.cpp) -- inherits this comparator through @c same_expression,
 * @c same_predicate, @c match_predicates, @c same_relation, @c optional_filters_covered, and
 * @c intersect_optional_filters.
 *
 * Two expressions match only when all of the following hold:
 *  1. Both belong to the same allow-listed @c duckdb::ExpressionClass
 *     (@c duckdb::ExpressionClass::BOUND_COLUMN_REF, @c duckdb::ExpressionClass::BOUND_REF,
 *     @c duckdb::ExpressionClass::BOUND_LAMBDA_REF, @c duckdb::ExpressionClass::BOUND_CONSTANT,
 *     @c duckdb::ExpressionClass::BOUND_CONJUNCTION, @c duckdb::ExpressionClass::BOUND_OPERATOR,
 *     @c duckdb::ExpressionClass::BOUND_CASE, @c duckdb::ExpressionClass::BOUND_LAMBDA, or
 *     @c duckdb::ExpressionClass::BOUND_FUNCTION), have the same @c duckdb::ExpressionType, and
 *     carry exact matching @c duckdb::LogicalType values (including raw `STRUCT`/`UNION`
 *     field-name spelling and `VARCHAR` collations; extension types fail closed).
 *  2. Constants match bit- or field-exactly: `FLOAT` and `DOUBLE` reject `NaN` and compare
 *     IEEE-754 bits (so `+0.0` matches `+0.0` and `-0.0` matches `-0.0`, while `+0.0` and `-0.0`
 *     never match); `INTERVAL` compares raw `(months, days, micros)` at top level and every
 *     nesting depth; non-NULL `VARIANT` constants fail closed; NULL constants match when their
 *     exact types match; nested constants recurse element by element.
 *  3. If either expression satisfies @c can_throw, every @c duckdb::BoundConjunctionExpression
 *     matches children in identical positional order; otherwise safe conjunctions match children
 *     as an unordered multiset using the same fail-closed structural comparator.
 *  4. @c duckdb::BoundFunctionExpression nodes match exact function identity, child expressions,
 *     and only explicitly vetted @c duckdb::FunctionData bind info (see
 *     @c sirius_plan_expression_equality.cpp for the audited allow-list). Any unknown
 *     @c duckdb::ExpressionClass or unvetted non-null bind info fails closed.
 *
 * @param a First bound expression to compare.
 * @param b Second bound expression to compare.
 * @return @c true if @p a and @p b are proven structurally equivalent; @c false otherwise.
 */
[[nodiscard]] bool same_expression(duckdb::Expression const& a, duckdb::Expression const& b);

/**
 * @brief Determine whether @p a and @p b are equivalent predicates under @c same_expression or as
 *        flipped built-in comparisons.
 *
 * Returns @c true when @c same_expression(@p a, @p b) holds, or when @p a and @p b are flipped
 * built-in @c duckdb::BoundComparisonExpression nodes (such as `x < y` and `y > x`) whose
 * canonical function descriptors, bind info, and swapped operands each match under the fail-closed
 * structural comparator. Comparisons evaluate both operands regardless of order, so flipping the
 * operands preserves both results and runtime errors.
 *
 * @param a First bound predicate expression to compare.
 * @param b Second bound predicate expression to compare.
 * @return @c true if @p a and @p b are equivalent predicates; @c false otherwise.
 */
[[nodiscard]] bool same_predicate(duckdb::Expression const& a, duckdb::Expression const& b);

namespace detail {

/**
 * @brief Pair each element of @p subset with a distinct matching element of @p superset under
 *        @p matches.
 *
 * Shared one-to-one greedy matching helper used by @c match_predicates and by unordered
 * @c duckdb::BoundConjunctionExpression matching in @c sirius_plan_expression_equality.cpp.
 *
 * @tparam Subset   Forward range holding elements to pair from.
 * @tparam Superset Forward range holding candidate elements to pair into.
 * @tparam Pred     Binary predicate comparing one element of @p Subset with one of @p Superset.
 * @param subset    Elements that must each find a distinct match in @p superset.
 * @param superset  Candidate elements to match against @p subset.
 * @param matches   Equivalence predicate tested on each candidate pair.
 * @return A vector parallel to @p superset where each entry holds the paired index in @p subset
 *         (or @c std::nullopt when unpaired), or @c std::nullopt if any element of @p subset has
 *         no distinct match.
 */
template <std::ranges::forward_range Subset, std::ranges::forward_range Superset, class Pred>
  requires std::predicate<Pred const&,
                          std::ranges::range_reference_t<Subset const>,
                          std::ranges::range_reference_t<Superset const>>
[[nodiscard]] std::optional<std::vector<std::optional<std::size_t>>> pair_one_to_one(
  Subset const& subset, Superset const& superset, Pred const& matches)
{
  std::vector<std::optional<std::size_t>> paired(std::ranges::distance(superset), std::nullopt);
  std::size_t subset_index = 0;
  for (auto const& element : subset) {
    bool found    = false;
    std::size_t i = 0;
    for (auto const& candidate : superset) {
      if (!paired[i].has_value() && matches(element, candidate)) {
        paired[i] = subset_index;
        found     = true;
        break;
      }
      ++i;
    }
    if (!found) { return std::nullopt; }
    ++subset_index;
  }
  return paired;
}

}  // namespace detail

/**
 * @brief Forward range whose elements dereference to a @c duckdb::Expression (for example owned
 *        @c duckdb::unique_ptr elements or borrowed raw pointers).
 *
 * @tparam R Range type constrained by the concept.
 */
template <class R>
concept expression_pointer_range =
  std::ranges::forward_range<R const> && requires(std::ranges::range_reference_t<R const> element) {
    { *element } -> std::convertible_to<duckdb::Expression const&>;
  };

/**
 * @brief Pair each condition of @p subset with a distinct equivalent condition of @p superset
 *        under @c same_predicate.
 *
 * Both ranges must read the same columns, such as the canonical leaf columns of two flattened
 * trees whose leaves read the same rows. Used by scalar subquery scan sharing
 * (@c sirius_plan_scalar_subquery_scan_sharing.cpp) to identify added conditions and verify
 * relative predicate order, by @c delim_cte_rewrites.cpp and
 * @c sirius_plan_delim_aggregate_reuse.cpp to verify equal predicate sets, and by @c same_relation
 * in @c sirius_plan_flat_tree.cpp.
 *
 * @tparam Subset   Range satisfying @c expression_pointer_range holding required conditions.
 * @tparam Superset Range satisfying @c expression_pointer_range holding candidate conditions.
 * @param subset    Conditions that must each pair with a distinct condition in @p superset.
 * @param superset  Conditions to pair against @p subset; unpaired entries are added conditions.
 * @return A vector parallel to @p superset holding, for each condition, the paired index in
 *         @p subset (or @c std::nullopt for unpaired added conditions), or @c std::nullopt when
 *         any condition of @p subset has no pair.
 */
template <expression_pointer_range Subset, expression_pointer_range Superset>
[[nodiscard]] std::optional<std::vector<std::optional<std::size_t>>> match_predicates(
  Subset const& subset, Superset const& superset)
{
  return detail::pair_one_to_one(
    subset, superset, [](auto const& a, auto const& b) { return same_predicate(*a, *b); });
}

/// `x = y` between two plain columns.
std::optional<std::pair<duckdb::ColumnBinding, duckdb::ColumnBinding>> column_equality(
  duckdb::Expression const& predicate);

/// Whether @p a and @p b hold the same rows over their leaf columns. Returns, for each leaf of
/// @p b, the leaf of @p a that reads the same rows, or nullopt when sameness is not proven.
///
/// Both trees must have only scan leaves, and each leaf must read the same rows as exactly one leaf
/// of the other (so a tree reading one source twice never matches). Their plain `x = y` predicates
/// must put the same leaf columns into the same equality classes, and their other predicates must
/// be equal multisets under `same_predicate`. Neither the join order nor the form of the equalities
/// matters: `a = b AND b = c` matches `a = c AND b = a`. Optional filters are not compared.
[[nodiscard]] std::optional<std::vector<std::size_t>> same_relation(duckdb::ClientContext& context,
                                                                    flat_tree const& a,
                                                                    flat_tree const& b);

/// Whether each optional filter on leaf @p supplier_leaf of @p supplier, read over the columns of
/// leaf @p user_leaf of @p user, is one of that leaf's optional filters (`same_predicate`). The two
/// leaves read the same rows. When it holds, the rows read through the supplier's leaf can stand in
/// for the user's: each row they may lack fails an optional filter of the user's own, so the user
/// needs none of them.
[[nodiscard]] bool optional_filters_covered(flat_tree const& supplier,
                                            std::size_t supplier_leaf,
                                            flat_tree const& user,
                                            std::size_t user_leaf);

/**
 * @brief Determine whether @p expression can raise a runtime error when evaluated.
 *
 * Checks @c duckdb::Expression::CanThrow on @p expression and recursively inspects hidden children
 * skipped by @c duckdb::ExpressionIterator::EnumerateChildren (standalone
 * @c duckdb::BoundLambdaExpression bodies and captures via @c visit_lambda_children, and optional
 * filter inner expressions). Used by @c same_expression to enforce ordered conjunction matching
 * and by planner rewrites such as @c sirius_plan_scalar_subquery_scan_sharing.cpp to guard added
 * conditions, aggregate arguments, and dropped projections.
 *
 * @param expression Bound expression to inspect.
 * @return @c true if @p expression or any of its nested or hidden subexpressions can throw;
 *         @c false otherwise.
 */
[[nodiscard]] bool can_throw(duckdb::Expression const& expression);

/**
 * @brief Verify that every paired throwing predicate preserves its relative position against every
 *        other paired predicate in @p subset and @p superset.
 *
 * @c duckdb::LogicalFilter evaluates its predicates in vector order, so moving a guard predicate
 * across a throwing predicate (for example `k % 2 = 0 AND CAST(d AS TINYINT) > 0` versus
 * `CAST(d AS TINYINT) > 0 AND k % 2 = 0`) changes which rows raise an error. Rewrites that replace
 * one side's filter chain with the other's -- @c delim_cte_rewrites.cpp and
 * @c sirius_plan_delim_aggregate_reuse.cpp -- call this after @c match_predicates to reject
 * pairings where any predicate satisfying @c can_throw changes relative order with another paired
 * predicate.
 *
 * @tparam Subset   Range satisfying @c expression_pointer_range holding the first predicate list.
 * @tparam Superset Range satisfying @c expression_pointer_range holding the second predicate list.
 * @param subset    First predicate list passed to @c match_predicates.
 * @param superset  Second predicate list passed to @c match_predicates.
 * @param paired    Pairing vector returned by @c match_predicates(@p subset, @p superset).
 * @return @c true if every paired predicate satisfying @c can_throw keeps the same before/after
 *         order relative to every other paired predicate in @p subset and @p superset; @c false
 *         otherwise.
 */
template <expression_pointer_range Subset, expression_pointer_range Superset>
[[nodiscard]] bool same_throwing_predicate_order(Subset const& subset,
                                                 Superset const& superset,
                                                 std::span<std::optional<std::size_t> const> paired)
{
  std::vector<bool> subset_throws;
  subset_throws.reserve(std::ranges::distance(subset));
  for (auto const& predicate : subset) {
    subset_throws.push_back(can_throw(*predicate));
  }
  struct paired_entry {
    std::size_t subset_index;
    std::size_t superset_index;
    bool throws;
  };
  std::vector<paired_entry> entries;
  entries.reserve(subset_throws.size());
  std::size_t superset_index = 0;
  for (auto const& predicate : superset) {
    if (superset_index < paired.size() && paired[superset_index].has_value()) {
      auto const subset_index = *paired[superset_index];
      if (subset_index >= subset_throws.size()) { return false; }
      bool const throws = subset_throws[subset_index] || can_throw(*predicate);
      entries.push_back({subset_index, superset_index, throws});
    }
    ++superset_index;
  }
  for (std::size_t a = 0; a < entries.size(); ++a) {
    if (!entries[a].throws) { continue; }
    for (std::size_t b = 0; b < entries.size(); ++b) {
      if (b == a) { continue; }
      bool const before_in_subset   = entries[b].subset_index < entries[a].subset_index;
      bool const before_in_superset = entries[b].superset_index < entries[a].superset_index;
      if (before_in_subset != before_in_superset) { return false; }
    }
  }
  return true;
}

/**
 * @brief Determine whether any predicate or output column expression of @p tree can raise a
 *        runtime error when evaluated.
 *
 * Delegates each predicate and resolved output column in @p tree to @c can_throw. Used by equal
 * join sharing (@c equal_join_sharing.cpp) and subquery aggregate reuse
 * (@c subquery_aggregate_reuse.cpp) to decline sharing subtrees whose expressions may evaluate on
 * different row sets after rewriting.
 *
 * @param tree Flattened logical subtree whose predicates and columns are checked.
 * @return @c true if any predicate or resolved column expression in @p tree satisfies
 *         @c can_throw; @c false otherwise.
 */
[[nodiscard]] bool can_throw(flat_tree const& tree);

/// A copy of @p expression, an expression over the canonical leaf columns of one tree, with each
/// column `(leaf, c)` renamed `(leaf_of[leaf], c)`. Throws `sirius::internal_exception` if any
/// referenced leaf ordinal is out of range for @p leaf_of.
[[nodiscard]] duckdb::unique_ptr<duckdb::Expression> remap_leaves(
  duckdb::Expression const& expression, std::span<std::size_t const> leaf_of);

/// Keep an optional scan filter term on @p kept_get only when @p dropped_get carries an equal
/// optional filter (`same_expression`) on the same base column.
void intersect_optional_filters(duckdb::LogicalGet& kept_get,
                                duckdb::LogicalGet const& dropped_get);

}  // namespace sirius::planner::flat
