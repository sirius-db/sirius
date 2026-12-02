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

#include "duckdb/common/unique_ptr.hpp"
#include "duckdb/planner/column_binding_map.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/logical_operator.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace duckdb {
class ClientContext;
class LogicalAggregate;
class LogicalGet;
}  // namespace duckdb

/// A tree of inner joins, cross products, filters and projections over leaves is the product of
/// its leaves filtered by the conjunction of every predicate in it, whatever the join order.
/// Flattening puts a subtree into that form: its leaves, its predicates, and each output column
/// as an expression over leaf columns. Expressions name a leaf column canonically as
/// `ColumnBinding(leaf ordinal, column)`. A scan's column is its base-table column, so the same
/// column of two scans of one source has the same number, and two flattened subtrees whose leaves
/// read the same rows can be compared predicate by predicate.
namespace sirius::planner::flat {

enum class leaf_kind { scan, cte_ref, keys, opaque };

struct leaf {
  leaf_kind kind;
  duckdb::LogicalOperator* op;
};

struct flat_tree {
  std::vector<leaf> leaves;
  /// Output binding to its value over the leaf columns
  duckdb::column_binding_map_t<duckdb::unique_ptr<duckdb::Expression>> columns;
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

/// The plain base-table column behind slot @p slot of the column ids of @p get.
std::optional<duckdb::idx_t> base_column(duckdb::LogicalGet const& get, duckdb::idx_t slot);

/// Flatten @p op into @p tree. Operators other than inner joins, cross products, filters,
/// projections, scans and (with @p keys) the key source become opaque leaves. A scan's filters
/// become predicates, except DuckDB's optional filters: pruning hints (such as sparse OR/IN
/// zone-map hints or a Top-N's dynamic filter) that are TRUE for every row its branch needs.
/// Leaving them out lets scans that differ only in per-branch pruning hints match, while callers
/// that share one scan across branches must intersect or strip its optional filters. False when a
/// predicate or column cannot be expressed over the leaves.
bool flatten(duckdb::LogicalOperator& op, flat_tree& tree, key_source* keys);

/// Whether two scans read the same view of the same source, including what selects its rows (two
/// Iceberg snapshots of the same files are different sources; a sampled scan draws rows at random
/// and never matches).
bool same_source(duckdb::ClientContext& context,
                 duckdb::LogicalGet const& a,
                 duckdb::LogicalGet const& b);

/// Whether two leaves produce the same rows: scans of one view, or scans of one CTE.
bool same_rows(duckdb::ClientContext& context, leaf const& a, leaf const& b);

std::vector<duckdb::ColumnBinding> columns_read(duckdb::Expression const& expression);

/// Whether @p a and @p b are the same expression. Unlike `Expression::Equals`, a floating-point
/// zero is not taken for its negation: an expression that reads a floating-point zero constant
/// other than as an operand of a comparison (where `-0.0 = 0.0`) is never proven the same.
[[nodiscard]] bool same_expression(duckdb::Expression const& a, duckdb::Expression const& b);

/// The same expression (`same_expression`), or the same comparison with its operands swapped.
bool same_predicate(duckdb::Expression const& a, duckdb::Expression const& b);

/// `x = y` between two plain columns.
std::optional<std::pair<duckdb::ColumnBinding, duckdb::ColumnBinding>> column_equality(
  duckdb::Expression const& predicate);

/// Whether @p a and @p b hold the same rows over their leaf columns. Returns, for each leaf of
/// @p b, the leaf of @p a that reads the same rows, or nullopt when sameness is not proven.
///
/// Both trees must have only scan leaves, and each leaf must read the same rows as exactly one leaf
/// of the other (so a tree reading one source twice never matches). Their plain `x = y`
/// predicates must put the same leaf columns into the same equality classes, and their other
/// predicates must be equal multisets under `same_predicate`. Neither the join order nor the form
/// of the equalities matters: `a = b AND b = c` matches `a = c AND b = a`. DuckDB's optional scan
/// filters (`flatten` leaves them out) are not compared here; callers that share one scan across
/// both trees must keep only the optional filters valid for both.
[[nodiscard]] std::optional<std::vector<std::size_t>> same_relation(duckdb::ClientContext& context,
                                                                    flat_tree const& a,
                                                                    flat_tree const& b);

/// A copy of @p expression, an expression over the canonical leaf columns of one tree, with each
/// column `(leaf, c)` renamed `(leaf_of[leaf], c)`. Throws `duckdb::InternalException` if any
/// referenced leaf ordinal is out of range for @p leaf_of.
[[nodiscard]] duckdb::unique_ptr<duckdb::Expression> remap_leaves(
  duckdb::Expression const& expression, std::span<std::size_t const> leaf_of);

/// Keep an optional scan filter term on @p kept_get only when @p dropped_get carries an equal
/// optional filter (`same_expression`) on the same base column.
void intersect_optional_filters(duckdb::LogicalGet& kept_get,
                                duckdb::LogicalGet const& dropped_get);

}  // namespace sirius::planner::flat
