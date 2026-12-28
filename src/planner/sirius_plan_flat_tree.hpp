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
#include "planner/sirius_plan_expression_equality.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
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
 * @brief Relational-equivalence flattening for planner rewrites.
 *
 * A tree of inner joins, cross products, filters, and projections over leaves is the product of
 * its leaves filtered by the conjunction of every predicate in it, whatever the join order.
 * @c flatten puts a subtree into a @c flat_tree: its leaves, its predicates, and each output
 * column as an expression over leaf columns, naming leaf columns canonically as
 * @c duckdb::ColumnBinding(leaf_ordinal, column).
 *
 * Flattening erases operator boundaries and evaluation order, so @c flatten requires an explicit
 * @c throw_policy deciding whether throwing expressions are ignored, rejected as written, or
 * rejected if they can still throw after @c duckdb::ExpressionRewriter runs.
 *
 * Optional scan filters (pruning hints that hold on every row a branch needs) stay on their
 * @c leaf apart from @c flat_tree::predicates; use @c optional_filters_covered before handing one
 * branch's rows to another.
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

/**
 * @brief Policy controlling how @c flatten handles expressions that can raise a runtime error.
 *
 * Checked on each flattened operator's own expressions before projection substitution so a
 * constant defined in a lower projection cannot hide a throwing expression above it.
 */
class throw_policy {
 public:
  /// Do not reject throwing expressions while flattening.
  [[nodiscard]] static constexpr throw_policy ignore() noexcept
  {
    return throw_policy(mode::ignore, nullptr);
  }

  /// Reject any flattened operator expression or scan filter that satisfies @c can_throw.
  [[nodiscard]] static constexpr throw_policy reject() noexcept
  {
    return throw_policy(mode::reject, nullptr);
  }

  /// Reject any flattened operator expression that satisfies @c can_throw_after_expression_rewrite
  /// under @p context (scan filters are checked as written because @c duckdb::ExpressionRewriter
  /// does not visit @c duckdb::LogicalGet::table_filters).
  [[nodiscard]] static throw_policy reject_after_rewrite(duckdb::ClientContext& context) noexcept
  {
    return throw_policy(mode::reject_after_rewrite, &context);
  }

  [[nodiscard]] bool rejects(duckdb::Expression const& expression) const;
  [[nodiscard]] bool rejects_scan_filter(duckdb::Expression const& filter) const;

 private:
  enum class mode : std::uint8_t { ignore, reject, reject_after_rewrite };

  constexpr throw_policy(mode check_mode, duckdb::ClientContext* context) noexcept
    : mode_(check_mode), context_(context)
  {
  }

  mode mode_;
  duckdb::ClientContext* context_;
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

/// Flatten @p op into @p tree under @p policy. Operators other than inner joins, cross products,
/// filters, projections, scans and (with @p keys) the key source become opaque leaves. A scan's
/// filters become predicates, except its optional filters, which stay on its leaf. Returns false
/// when a predicate or column cannot be expressed over the leaves or violates @p policy.
bool flatten(duckdb::LogicalOperator& op, flat_tree& tree, key_source* keys, throw_policy policy);

/**
 * @brief Captured source identity of one @c duckdb::LogicalGet for comparing or grouping scans
 *        under @c same_source without recapturing bound read views.
 */
struct scan_source {
  duckdb::Identifier function_name;                    ///< Bound table function name
  duckdb::vector<duckdb::LogicalType> returned_types;  ///< Output column types of the scan
  duckdb::vector<duckdb::Identifier> names;            ///< Output column names of the scan
  std::shared_ptr<sirius::op::scan::bound_read_identity const>
    identity;                                            ///< Stable bound read identity and hash
  bool selector_evidence_required = false;               ///< Whether selector evidence is required
  std::optional<std::string> logical_selector_evidence;  ///< Evaluated logical selector evidence

  [[nodiscard]] std::size_t hash() const noexcept;
  [[nodiscard]] bool operator==(scan_source const& other) const;
};

/// Capture the @c scan_source identity of @p scan via @c sirius::op::scan::capture_bound_read_view,
/// or return @c std::nullopt if @p scan is sampled, uncapturable, or lacks required selector
/// evidence.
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

/// Decoded same-exact-type plain-column equality `lhs = rhs` extracted by @c column_equality.
struct column_equality_match {
  duckdb::ColumnBinding lhs;
  duckdb::ColumnBinding rhs;
  duckdb::LogicalType type;
};

/// Match a plain `lhs = rhs` equality comparison between two column references with null bind info
/// and @c same_exact_type agreement.
[[nodiscard]] std::optional<column_equality_match> column_equality(
  duckdb::Expression const& predicate);

/// Determine whether @p a and @p b hold the same rows over their scan leaves (ignoring optional
/// filters), matching equality classes and remaining predicates under @c same_predicate. Returns
/// for each leaf of @p b the matching leaf ordinal in @p a, or @c std::nullopt.
[[nodiscard]] std::optional<std::vector<std::size_t>> same_relation(duckdb::ClientContext& context,
                                                                    flat_tree const& a,
                                                                    flat_tree const& b);

/// Determine whether every optional filter on @p supplier's @p supplier_leaf (rebound onto
/// @p user_leaf) matches an optional filter on @p user's @p user_leaf under @c same_predicate.
[[nodiscard]] bool optional_filters_covered(duckdb::ClientContext& context,
                                            flat_tree const& supplier,
                                            std::size_t supplier_leaf,
                                            flat_tree const& user,
                                            std::size_t user_leaf);

/**
 * @brief Determine whether an unoptimized operator expression @p expression can still raise a
 *        runtime error after @c duckdb::ExpressionRewriter simplifies it under @p context.
 *
 * Strictly for pre-optimizer passes inspecting unflattened operator expressions before DuckDB's
 * @c duckdb::OptimizerType::EXPRESSION_REWRITER folds literals such as `DATE '1994-06-01'` and
 * simplifies date-interval comparisons. When @c can_throw(@p expression) holds and
 * @c duckdb::OptimizerType::EXPRESSION_REWRITER is enabled, simplifies a copy with
 * @c duckdb::ConstantFoldingRule and @c duckdb::ComparisonSimplificationRule and re-checks
 * @c can_throw.
 */
[[nodiscard]] bool can_throw_after_expression_rewrite(duckdb::Expression const& expression,
                                                      duckdb::ClientContext& context);

/// A copy of @p expression, an expression over the canonical leaf columns of one tree, with each
/// column `(leaf, c)` renamed `(leaf_of[leaf], c)`. Throws `sirius::internal_exception` if any
/// referenced leaf ordinal is out of range for @p leaf_of.
[[nodiscard]] duckdb::unique_ptr<duckdb::Expression> remap_leaves(
  duckdb::Expression const& expression, std::span<std::size_t const> leaf_of);

/// Keep an optional scan filter term on @p kept_get only when @p dropped_get carries an equal
/// optional filter (@c same_expression) on the same base column.
void intersect_optional_filters(duckdb::LogicalGet& kept_get,
                                duckdb::LogicalGet const& dropped_get);

}  // namespace sirius::planner::flat
