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

/// Visit every expression attached to a lambda node that `ExpressionIterator::EnumerateChildren`
/// skips: a `BoundLambdaExpression`'s body and captures, or a lambda function's bind-data body.
/// Stops early and returns false as soon as @p visit returns false.
[[nodiscard]] bool visit_lambda_children(duckdb::Expression const& expression,
                                         absl::FunctionRef<bool(duckdb::Expression const&)> visit);

/// Whether @p a and @p b are the same expression under the flat tree's three-part rule:
///  1. Equal under DuckDB's expression equality (`Expression::Equals`).
///  2. Neither holds a declined constant:
///       - a float `-0.0`,
///       - NaN,
///       - a float `0.0` other than as a direct operand of a comparison,
///       - a NULL nested constant whose type holds floats, other than as a direct operand of a
///         comparison,
///       - an interval inside a nested constant,
///       - (conservatively) any non-NULL VARIANT constant or non-NULL nested constant whose type
///         contains FLOAT, DOUBLE, INTERVAL or VARIANT.
///  3. If either can throw, they have their operands in the same order at every node whose DuckDB
///     equality ignores child order (`BoundConjunctionExpression`).
///
/// DuckDB's expression equality treats `0.0` and `-0.0` as equal, and any two NaNs, though dividing
/// by `0.0` and by `-0.0` gives infinities of opposite sign, so the two expressions differ. Inside
/// a nested constant it also treats an interval of 1 month as equal to one of 30 days; a top-level
/// interval compares exactly. Positive `0.0` and nested float NULLs outside direct comparisons
/// stay declined so that such expressions are not newly paired across other `Expression::Equals`
/// equivalences.
///
/// DuckDB's `BoundConjunctionExpression::Equals` also ignores the order of `AND` and `OR` operands.
/// When an operand can throw, short-circuit evaluation makes `A OR B` and `B OR A` differ on which
/// rows raise an error, so any condition with a throwing subexpression requires the same operand
/// order everywhere.
///
/// Declined constants, throwability (`Expression::CanThrow`, which already checks bound lambda
/// functions), and operand order are checked across the expression's children, inside lambda bodies
/// and captures (`visit_lambda_children`), and inside optional filter wrappers. A constant or
/// expression a function keeps only in other bind data, which DuckDB's equality compares by the
/// function's own rules, goes unchecked.
[[nodiscard]] bool same_expression(duckdb::Expression const& a, duckdb::Expression const& b);

/// The same expression (`same_expression`), or the same comparison with its operands swapped (each
/// swapped pair matching under `same_expression`; a comparison evaluates both operands whatever
/// their order).
[[nodiscard]] bool same_predicate(duckdb::Expression const& a, duckdb::Expression const& b);

/// A forward range whose elements dereference to a `duckdb::Expression` (owned `unique_ptr`s or
/// borrowed pointers).
template <class R>
concept expression_pointer_range =
  std::ranges::forward_range<R const> && requires(std::ranges::range_reference_t<R const> element) {
    { *element } -> std::convertible_to<duckdb::Expression const&>;
  };

/// Pair each condition of @p subset with a distinct, same condition of @p superset under
/// `same_predicate`. Both ranges must read the same columns, such as the canonical leaf columns of
/// two flattened trees whose leaves read the same rows.
///
/// Returns, per condition of @p superset, whether it was paired (so the unpaired ones are the
/// conditions @p superset adds), or `std::nullopt` when a condition of @p subset has no pair.
[[nodiscard]] std::optional<std::vector<bool>> match_predicates(
  expression_pointer_range auto const& subset, expression_pointer_range auto const& superset)
{
  std::vector<bool> paired(std::ranges::distance(superset), false);
  for (auto const& predicate : subset) {
    bool found    = false;
    std::size_t i = 0;
    for (auto const& candidate : superset) {
      if (!paired[i] && same_predicate(*predicate, *candidate)) {
        paired[i] = found = true;
        break;
      }
      ++i;
    }
    if (!found) { return std::nullopt; }
  }
  return paired;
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

/// Whether @p expression can throw when evaluated (`duckdb::Expression::CanThrow`, plus standalone
/// `BoundLambdaExpression` bodies/captures and optional filter wrappers).
[[nodiscard]] bool can_throw(duckdb::Expression const& expression);

/// Whether a column value or predicate of @p tree can throw when evaluated.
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
