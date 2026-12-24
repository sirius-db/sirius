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

/**
 * @brief Relational-equivalence flattening and structural expression comparison for planner
 *        rewrites.
 *
 * A tree of inner joins, cross products, filters, and projections over leaves is the product of
 * its leaves filtered by the conjunction of every predicate in it, whatever the join order.
 * @c flatten puts a subtree into a @c flat_tree: its leaves, its predicates, and each output
 * column as an expression over leaf columns. Expressions name a leaf column canonically as
 * @c duckdb::ColumnBinding(leaf_ordinal, column). A scan's column is its base-table column, so the
 * same column of two scans of one source has the same number, and two flattened subtrees whose
 * leaves read the same rows can be compared predicate by predicate.
 *
 * Flattening is a relational-equivalence model: it intentionally erases operator boundaries and
 * evaluation order (@c duckdb::LogicalGet::table_filters filter sets, sequential short-circuiting
 * @c duckdb::LogicalFilter chains, eager @c duckdb::LogicalProjection layers, and join order).
 * Rewrites must therefore decline whenever @c can_throw holds on any flattened subtree that is
 * dropped or whose rows or position in the plan change (for example, lifting a scan chain into a
 * materialized CTE above a join loses any runtime filter from that join), so runtime errors cannot
 * be suppressed or newly raised.
 *
 * An optional filter is a scan filter DuckDB adds only to prune (such as a sparse `OR`/`IN` filter
 * or a Top-N dynamic filter): it is TRUE for every row its query branch needs, so it may remove
 * other rows. It does not define the rows a tree holds, so @c flatten keeps it on its @c leaf,
 * apart from the predicates. A pass that hands the rows one branch computed to another branch must
 * check that the other branch needs none of the rows they may have lost
 * (@c optional_filters_covered).
 */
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
 * @brief Perform a fail-closed exact comparison of two @c duckdb::LogicalType values.
 *
 * Requires strict agreement on every relevant type parameter (including raw `STRUCT`/`UNION`
 * field-name spelling, `VARCHAR` collations, and `GEOMETRY` CRS metadata) and fails closed on
 * extension, internal, or unknown types. Used by @c same_expression, @c same_predicate,
 * @c column_equality, and planner rewrites (@c sirius_plan_delim_aggregate_reuse.cpp,
 * @c delim_cte_rewrites.cpp, and @c subquery_aggregate_reuse.cpp) wherever DuckDB's loose
 * @c duckdb::LogicalType::operator== is insufficient.
 *
 * @param a First logical type to compare.
 * @param b Second logical type to compare.
 * @return @c true if @p a and @p b are allow-listed types with identical parameters and metadata;
 *         @c false otherwise.
 */
[[nodiscard]] bool same_exact_type(duckdb::LogicalType const& a, duckdb::LogicalType const& b);

/**
 * @brief Determine whether SQL equality (`=`) holds only for identical values of @p type.
 *
 * When @c true, one equal value may stand in for another under arbitrary deterministic expressions.
 * Returns @c false for floating point (`-0.0 = +0.0`), intervals (`1 month = 30 days`),
 * `TIME_TZ`, collated `VARCHAR`, and nested or extension types. Used by
 * @c sirius_plan_delim_aggregate_reuse.cpp and @c subquery_aggregate_reuse.cpp when substituting
 * or filtering across equated join keys.
 *
 * @param type Logical type to classify.
 * @return @c true if `a = b` implies identical values of @p type; @c false otherwise.
 */
[[nodiscard]] bool equality_is_identity(duckdb::LogicalType const& type);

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
 * (@c delim_cte_rewrites.cpp) -- as well as aggregate input/order deduplication in
 * @c sirius_plan_aggregate.cpp inherits this comparator through @c same_expression,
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
 *        canonical built-in comparisons validated against @p context's host system catalog.
 *
 * Returns @c true when @c same_expression(@p a, @p b) holds, or when @p a and @p b are canonical
 * built-in @c duckdb::BoundComparisonExpression nodes (matching either in the same direction across
 * host-bound and synthetic comparison descriptors or as flipped comparisons such as `x < y` and
 * `y > x`) whose function descriptors, bind info, and operands each match under the fail-closed
 * structural comparator. Comparisons evaluate both operands regardless of order, so flipping the
 * operands preserves both results and runtime errors.
 *
 * @param context DuckDB client context whose host system catalog supplies canonical comparison
 *                callbacks.
 * @param a       First bound predicate expression to compare.
 * @param b       Second bound predicate expression to compare.
 * @return @c true if @p a and @p b are equivalent predicates; @c false otherwise.
 */
[[nodiscard]] bool same_predicate(duckdb::ClientContext& context,
                                  duckdb::Expression const& a,
                                  duckdb::Expression const& b);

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
 * @brief Pair each condition of @p subset with a distinct equivalent condition of @p superset under
 *        @c same_predicate.
 *
 * Both ranges must read the same columns, such as the canonical leaf columns of two flattened trees
 * whose leaves read the same rows.
 *
 * @tparam Subset   Range satisfying @c expression_pointer_range holding required conditions.
 * @tparam Superset Range satisfying @c expression_pointer_range holding candidate conditions.
 * @param context   DuckDB client context whose host system catalog validates built-in comparisons.
 * @param subset    Conditions that must each pair with a distinct condition in @p superset.
 * @param superset  Conditions to pair against @p subset; unpaired entries are added conditions.
 * @return For each condition in @p superset, its paired index in @p subset (or @c std::nullopt for
 *         unpaired added conditions), or @c std::nullopt if any condition in @p subset has no pair.
 */
template <expression_pointer_range Subset, expression_pointer_range Superset>
[[nodiscard]] std::optional<std::vector<std::optional<std::size_t>>> match_predicates(
  duckdb::ClientContext& context, Subset const& subset, Superset const& superset)
{
  return detail::pair_one_to_one(subset, superset, [&context](auto const& a, auto const& b) {
    return same_predicate(context, *a, *b);
  });
}

/**
 * @brief Decoded same-type plain-column equality `lhs = rhs` extracted by @c column_equality.
 *
 * Returned by @c column_equality so @c same_relation, @c sirius_plan_delim_aggregate_reuse.cpp,
 * and @c delim_cte_rewrites.cpp share one exact-type, null-bind-info equality check instead of
 * downcasting @c duckdb::BoundFunctionExpression nodes independently.
 */
struct column_equality_match {
  duckdb::ColumnBinding lhs;  ///< Left-hand column binding
  duckdb::ColumnBinding rhs;  ///< Right-hand column binding
  duckdb::LogicalType type;   ///< Shared exact logical type of @c lhs and @c rhs
};

/**
 * @brief Match a plain `lhs = rhs` equality comparison between two column references.
 *
 * Requires @c duckdb::ExpressionType::COMPARE_EQUAL with null @c duckdb::FunctionData bind info,
 * two non-null @c duckdb::BoundColumnRefExpression children, and exact type agreement under
 * @c same_exact_type.
 *
 * @param predicate Bound predicate expression to inspect.
 * @return The matched @c column_equality_match, or @c std::nullopt if @p predicate is not a plain
 *         same-type column equality.
 */
[[nodiscard]] std::optional<column_equality_match> column_equality(
  duckdb::Expression const& predicate);

/**
 * @brief Determine whether @p a and @p b hold the same rows over their leaf columns.
 *
 * Both trees must have only @c leaf_kind::scan leaves, and each leaf of @p b must read the same
 * rows (@c same_rows) as exactly one leaf of @p a (so a tree reading one source twice never
 * matches). Their plain @c column_equality predicates must induce identical equality classes over
 * leaf columns, and their remaining predicates must match one to one under @c same_predicate.
 * Neither join order nor spanning-tree equality form matters (`a = b AND b = c` matches
 * `a = c AND b = a`). Optional filters are not compared. Used by equal join sharing
 * (@c equal_join_sharing.cpp) and subquery aggregate reuse (@c subquery_aggregate_reuse.cpp).
 *
 * @param context DuckDB client context used to compare scan sources and validate built-in
 *                comparisons.
 * @param a       First flattened tree.
 * @param b       Second flattened tree.
 * @return For each leaf of @p b, the matching leaf ordinal in @p a, or @c std::nullopt when
 *         equivalence is not proven.
 */
[[nodiscard]] std::optional<std::vector<std::size_t>> same_relation(duckdb::ClientContext& context,
                                                                    flat_tree const& a,
                                                                    flat_tree const& b);

/**
 * @brief Determine whether @p user's optional filters cover every optional filter on @p supplier.
 *
 * Checks that every optional filter on leaf @p supplier_leaf of @p supplier, rebound onto leaf
 * @p user_leaf of @p user, matches one of @p user_leaf's optional filters under @c same_predicate.
 * Both leaves must read the same rows. When @c true, rows produced through @p supplier can stand
 * in for @p user without losing rows @p user needs. Used by scalar subquery scan sharing
 * (@c sirius_plan_scalar_subquery_scan_sharing.cpp), delim aggregate reuse
 * (@c sirius_plan_delim_aggregate_reuse.cpp), and subquery aggregate reuse
 * (@c subquery_aggregate_reuse.cpp).
 *
 * @param context       DuckDB client context used by @c same_predicate to validate built-in
 *                      comparisons.
 * @param supplier      Flattened tree supplying shared rows.
 * @param supplier_leaf Leaf ordinal within @p supplier.
 * @param user          Flattened tree consuming the shared rows.
 * @param user_leaf     Matching leaf ordinal within @p user.
 * @return @c true if every optional filter on @p supplier_leaf is matched by an optional filter on
 *         @p user_leaf; @c false otherwise.
 */
[[nodiscard]] bool optional_filters_covered(duckdb::ClientContext& context,
                                            flat_tree const& supplier,
                                            std::size_t supplier_leaf,
                                            flat_tree const& user,
                                            std::size_t user_leaf);

/**
 * @brief Determine whether @p expression can raise a runtime error when evaluated as written.
 *
 * Calls @c duckdb::Expression::CanThrow on @p expression and recursively inspects hidden children
 * skipped by @c duckdb::ExpressionIterator::EnumerateChildren (standalone
 * @c duckdb::BoundLambdaExpression bodies and captures via @c visit_lambda_children, and optional
 * filter inner expressions). Use this overload for post-optimizer plans and newly constructed
 * expressions whose runtime form will not undergo another @c duckdb::ExpressionRewriter pass.
 *
 * @param expression Bound expression to inspect.
 * @return @c true if @p expression or any of its nested or hidden subexpressions can throw;
 *         @c false otherwise.
 */
[[nodiscard]] bool can_throw(duckdb::Expression const& expression);

/**
 * @brief Determine whether any predicate, resolved column, or leaf optional filter of @p tree
 *        satisfies @c can_throw(duckdb::Expression const&).
 *
 * @param tree Flattened logical subtree to inspect.
 * @return @c true if any predicate, resolved column, or optional filter in @p tree can throw;
 *         @c false otherwise.
 */
[[nodiscard]] bool can_throw(flat_tree const& tree);

/**
 * @brief Determine whether an unoptimized operator expression @p expression can still raise a
 *        runtime error after @c duckdb::ExpressionRewriter simplifies it under @p context.
 *
 * Intended strictly for pre-optimizer passes (such as @c answer_exists_from_aggregate in
 * `delim_cte_rewrites.cpp`) operating on unflattened operator expressions before DuckDB's built-in
 * @c duckdb::OptimizerType::EXPRESSION_REWRITER runs. Pre-optimizer plans represent literals such
 * as `DATE '1994-06-01'` as fallible casts and date-interval predicates such as
 * `o_orderdate < DATE '1994-01-01' + INTERVAL '1' YEAR` with an implicit
 * `CAST(o_orderdate AS TIMESTAMP)` before @c duckdb::ExpressionRewriter simplifies them. When
 * @c can_throw(@p expression) is @c true and @c duckdb::OptimizerType::EXPRESSION_REWRITER is
 * enabled on @p context, this function simplifies a copy of @p expression with
 * @c duckdb::ConstantFoldingRule and @c duckdb::ComparisonSimplificationRule and re-checks
 * @c duckdb::Expression::CanThrow and hidden children. Do not call this on post-optimizer plans or
 * on expressions produced by substituting constants across projections, where the executable plan
 * will not receive that rewrite.
 *
 * @param expression Unflattened pre-optimizer bound expression to inspect.
 * @param context    DuckDB client context used to check optimizer settings and run the rewrite
 *                   rules on a copy.
 * @return @c true if @p expression can still throw after @c duckdb::ExpressionRewriter runs;
 *         @c false otherwise.
 */
[[nodiscard]] bool can_throw_after_expression_rewrite(duckdb::Expression const& expression,
                                                      duckdb::ClientContext& context);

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
