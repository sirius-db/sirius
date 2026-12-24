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

#include "duckdb/common/vector.hpp"
#include "duckdb/planner/column_binding.hpp"
#include "duckdb/planner/expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/logical_operator.hpp"
#include "planner/sirius_plan_flat_tree.hpp"

#include <cstddef>
#include <set>
#include <utility>
#include <vector>

/// What the rewrites of aggregates before DuckDB's optimizer share. There a subquery is still a
/// filter over cross products of scans that read whole tables, so a rewrite can take its scans,
/// predicates and columns apart (`flat::flatten`), and leave it to the optimizer to push the
/// filters down and to order the joins of what it builds from them.
namespace sirius::planner::early {

using expressions = duckdb::vector<duckdb::unique_ptr<duckdb::Expression>>;
/// A leaf's ordinal and one of its columns, as `flat` names them.
using leaf_column = std::pair<duckdb::idx_t, duckdb::idx_t>;

/// Replace each constant part of @p expression by its value. DuckDB's optimizer, which does this
/// too, has not run yet, and `CAST(8 + 10 AS DECIMAL)` counts as an expression that can throw.
void fold_constants(duckdb::ClientContext& context,
                    duckdb::unique_ptr<duckdb::Expression>& expression);

/// Whether a rewrite can read more columns from @p leaf and filter it differently: a scan nothing
/// has been pushed into yet.
[[nodiscard]] bool is_plain_scan(flat::leaf const& leaf);

/// Whether @p predicates has one that is the same as @p wanted.
[[nodiscard]] bool contains(expressions const& predicates, duckdb::Expression const& wanted);

[[nodiscard]] std::set<leaf_column> columns_of(duckdb::Expression const& expression);

/// Point each column @p expression reads at what @p target gives for it.
template <class Target>
void replace_columns(duckdb::unique_ptr<duckdb::Expression>& expression, Target&& target)
{
  duckdb::ExpressionIterator::VisitExpressionClassMutable(
    expression,
    duckdb::ExpressionClass::BOUND_COLUMN_REF,
    [&](duckdb::unique_ptr<duckdb::Expression>& ref) {
      auto& column            = ref->Cast<duckdb::BoundColumnRefExpression>();
      column.BindingMutable() = target(column.Binding());
    });
}

/// The scans of a flattened tree, and the columns a rewrite reads from them.
class scan_reads {
 public:
  /// The leaves of @p tree must be plain scans (`is_plain_scan`).
  explicit scan_reads(flat::flat_tree const& tree);

  /// The output column of its scan that holds the leaf column @p column. A column the scan does not
  /// output yet is added by `take`.
  duckdb::ColumnBinding read(duckdb::ColumnBinding column);

  /// Take the scans out of @p subtree, add the columns that were read, and return the cross product
  /// of the scans.
  duckdb::unique_ptr<duckdb::LogicalOperator> take(
    duckdb::unique_ptr<duckdb::LogicalOperator>& subtree);

 private:
  struct scan {
    duckdb::LogicalOperator* op;
    std::vector<duckdb::idx_t> slots;  ///< The base column behind each output slot
    std::size_t present;               ///< The slots the scan has already
  };
  std::vector<scan> scans_;
};

}  // namespace sirius::planner::early
