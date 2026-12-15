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

#include "planner/sirius_plan_flat_tree.hpp"

#include "duckdb/common/type_visitor.hpp"
#include "duckdb/common/types/value.hpp"
#include "duckdb/function/lambda_functions.hpp"
#include "duckdb/main/client_context.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_comparison_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_constant_expression.hpp"
#include "duckdb/planner/expression/bound_function_expression.hpp"
#include "duckdb/planner/expression/bound_lambda_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/filter/expression_filter.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "op/scan/table_scan/bound_read_view.hpp"
#include "sirius/exception.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sirius::planner::flat {

using duckdb::ColumnBinding;
using duckdb::Expression;
using duckdb::ExpressionClass;
using duckdb::ExpressionType;
using duckdb::LogicalOperator;
using duckdb::LogicalOperatorType;
using duckdb::LogicalType;
using duckdb::ProjectionIndex;
using duckdb::TableIndex;
using duckdb::unique_ptr;

unique_ptr<Expression> column(LogicalType const& type, ColumnBinding binding)
{
  return duckdb::make_uniq<duckdb::BoundColumnRefExpression>(type, binding);
}

bool is_column(Expression const& expression)
{
  return expression.GetExpressionClass() == ExpressionClass::BOUND_COLUMN_REF;
}

ColumnBinding binding_of(Expression const& expression)
{
  return expression.Cast<duckdb::BoundColumnRefExpression>().Binding();
}

ColumnBinding canonical(std::size_t leaf, duckdb::idx_t column)
{
  return ColumnBinding(TableIndex(leaf), ProjectionIndex(column));
}

/// @p expression over the tree's leaf columns, or null when it reads a column the tree does not
/// output or is volatile (it would be compared, not evaluated, but two calls are not equal).
unique_ptr<Expression> resolve(Expression const& expression, flat_tree const& tree)
{
  if (expression.IsVolatile()) { return nullptr; }
  auto copy     = expression.Copy();
  bool resolved = true;
  duckdb::ExpressionIterator::VisitExpressionClassMutable(
    copy, ExpressionClass::BOUND_COLUMN_REF, [&](unique_ptr<Expression>& ref) {
      auto const found = tree.columns.find(binding_of(*ref));
      if (found == tree.columns.end()) {
        resolved = false;
        return;
      }
      ref = found->second->Copy();
    });
  return resolved ? std::move(copy) : nullptr;
}

std::optional<duckdb::idx_t> base_column(duckdb::LogicalGet const& get, duckdb::idx_t slot)
{
  auto const& ids = get.GetColumnIds();
  if (slot >= ids.size() || !ids[slot].HasPrimaryIndex() || ids[slot].HasChildren() ||
      ids[slot].IsVirtualColumn() || ids[slot].GetPrimaryIndex() >= get.returned_types.size()) {
    return std::nullopt;
  }
  return ids[slot].GetPrimaryIndex();
}

namespace {

bool add_opaque(LogicalOperator& op, flat_tree& tree)
{
  auto const bindings = op.GetColumnBindings();
  if (bindings.size() != op.types.size()) { return false; }
  auto const id = tree.leaves.size();
  tree.leaves.push_back({leaf_kind::opaque, &op, {}});
  for (std::size_t i = 0; i < bindings.size(); ++i) {
    tree.columns[bindings[i]] = column(op.types[i], canonical(id, i));
  }
  return true;
}

/// Append each term of the conjunction @p filter to @p optional when it is an optional filter, and
/// to @p required otherwise.
void add_terms(unique_ptr<Expression> filter,
               std::vector<unique_ptr<Expression>>& required,
               std::vector<unique_ptr<Expression>>& optional)
{
  if (duckdb::ExpressionFilter::IsRootOptionalExpression(*filter)) {
    optional.push_back(std::move(filter));
    return;
  }
  if (filter->GetExpressionType() != ExpressionType::CONJUNCTION_AND) {
    required.push_back(std::move(filter));
    return;
  }
  for (auto& term : filter->Cast<duckdb::BoundConjunctionExpression>().GetChildrenMutable()) {
    add_terms(std::move(term), required, optional);
  }
}

/// A scan as a leaf, its pushed-down filters as predicates and its optional filters on the leaf.
/// False when a column or filter is not a plain base column, leaving the scan to be an opaque leaf.
bool add_scan(duckdb::LogicalGet& get, flat_tree& tree)
{
  if (!get.children.empty() || get.table_filters.HasMultiColumnFilters()) { return false; }
  auto const id       = tree.leaves.size();
  auto const bindings = get.GetColumnBindings();
  std::vector<std::pair<ColumnBinding, unique_ptr<Expression>>> columns;
  for (auto const& binding : bindings) {
    auto const base = base_column(get, binding.column_index);
    if (!base) { return false; }
    columns.emplace_back(binding, column(get.returned_types[*base], canonical(id, *base)));
  }
  std::vector<unique_ptr<Expression>> filters;
  std::vector<unique_ptr<Expression>> optional_filters;
  for (auto const& entry : get.table_filters) {
    auto const base = base_column(get, entry.GetIndex().GetIndex());
    if (!base) { return false; }
    auto const tested = column(get.returned_types[*base], canonical(id, *base));
    add_terms(entry.Filter().ToExpression(*tested), filters, optional_filters);
  }
  tree.leaves.push_back({leaf_kind::scan, &get, std::move(optional_filters)});
  for (auto& [binding, value] : columns) {
    tree.columns[binding] = std::move(value);
  }
  for (auto& filter : filters) {
    tree.predicates.push_back(std::move(filter));
  }
  return true;
}

/// A scan of a materialized CTE as a leaf: every scan of one CTE reads the same rows.
bool add_cte_ref(duckdb::LogicalCTERef& ref, flat_tree& tree)
{
  if (ref.is_recurring || ref.correlated_columns != 0) { return false; }
  auto const id = tree.leaves.size();
  tree.leaves.push_back({leaf_kind::cte_ref, &ref, {}});
  for (std::size_t i = 0; i < ref.chunk_types.size(); ++i) {
    tree.columns[ColumnBinding(ref.table_index, ProjectionIndex(i))] =
      column(ref.chunk_types[i], canonical(id, i));
  }
  return true;
}

bool add_conditions(duckdb::LogicalComparisonJoin const& join, flat_tree& tree)
{
  for (auto const& condition : join.conditions) {
    if (!condition.IsComparison()) { return false; }
    auto lhs = resolve(condition.GetLHS(), tree);
    auto rhs = resolve(condition.GetRHS(), tree);
    if (!lhs || !rhs) { return false; }
    tree.predicates.push_back(duckdb::BoundComparisonExpression::Create(
      condition.GetComparisonType(), std::move(lhs), std::move(rhs)));
  }
  return true;
}

}  // namespace

/// A plain GROUP BY of its one group: no grouping sets beyond `{0}`, which DuckDB may leave
/// implicit.
bool grouped_by_its_group(duckdb::LogicalAggregate const& aggregate)
{
  if (aggregate.groups.size() != 1 || !aggregate.grouping_functions.empty()) { return false; }
  auto const& sets = aggregate.grouping_sets;
  return sets.empty() ||
         (sets.size() == 1 && sets[0].size() == 1 && sets[0].count(ProjectionIndex(0)) == 1);
}

namespace {

/// The distinct values of one CTE column, `[PROJECTION] <- AGGREGATE(GROUP BY ref.c) <- CTE_REF`,
/// as DuckDB builds a correlated subquery's distinct outer keys from its delim CTE.
struct distinct_cte_column {
  TableIndex cte;
  duckdb::idx_t column;
  ColumnBinding output;
  LogicalType type;
};

std::optional<distinct_cte_column> match_distinct_cte_column(LogicalOperator& op)
{
  auto* node                            = &op;
  duckdb::LogicalProjection* projection = nullptr;
  if (node->type == LogicalOperatorType::LOGICAL_PROJECTION) {
    projection = &node->Cast<duckdb::LogicalProjection>();
    if (projection->expressions.size() != 1 || !is_column(*projection->expressions[0])) {
      return std::nullopt;
    }
    node = node->children[0].get();
  }
  if (node->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY ||
      node->children.size() != 1) {
    return std::nullopt;
  }
  auto& distinct = node->Cast<duckdb::LogicalAggregate>();
  if (!distinct.expressions.empty() || distinct.groups.size() != 1 ||
      !grouped_by_its_group(distinct) || !is_column(*distinct.groups[0]) ||
      distinct.children[0]->type != LogicalOperatorType::LOGICAL_CTE_REF) {
    return std::nullopt;
  }
  ColumnBinding const group(distinct.group_index, ProjectionIndex(0));
  if (projection && !(binding_of(*projection->expressions[0]) == group)) { return std::nullopt; }
  auto const& ref   = distinct.children[0]->Cast<duckdb::LogicalCTERef>();
  auto const source = binding_of(*distinct.groups[0]);
  if (!(source.table_index == ref.table_index) || source.column_index >= ref.chunk_types.size()) {
    return std::nullopt;
  }
  return distinct_cte_column{
    ref.cte_index,
    source.column_index,
    projection ? ColumnBinding(projection->table_index, ProjectionIndex(0)) : group,
    distinct.groups[0]->GetReturnType()};
}

std::size_t add_keys(flat_tree& tree, key_source& keys, LogicalOperator& op)
{
  auto const id = tree.leaves.size();
  tree.leaves.push_back({leaf_kind::keys, &op, {}});
  keys.leaf = id;
  return id;
}

}  // namespace

/// Flatten @p op into @p tree. Operators other than inner joins, cross products, filters,
/// projections, scans and (with @p keys) the key source become opaque leaves. False when a
/// predicate or column cannot be expressed over the leaves.
bool flatten(LogicalOperator& op, flat_tree& tree, key_source* keys)
{
  switch (op.type) {
    case LogicalOperatorType::LOGICAL_GET:
      return add_scan(op.Cast<duckdb::LogicalGet>(), tree) || add_opaque(op, tree);
    case LogicalOperatorType::LOGICAL_CTE_REF:
      return add_cte_ref(op.Cast<duckdb::LogicalCTERef>(), tree) || add_opaque(op, tree);
    case LogicalOperatorType::LOGICAL_PROJECTION: {
      if (!flatten(*op.children[0], tree, keys)) { return false; }
      auto const& projection = op.Cast<duckdb::LogicalProjection>();
      for (std::size_t i = 0; i < projection.expressions.size(); ++i) {
        auto value = resolve(*projection.expressions[i], tree);
        if (!value) { return false; }
        tree.columns[ColumnBinding(projection.table_index, ProjectionIndex(i))] = std::move(value);
      }
      return true;
    }
    case LogicalOperatorType::LOGICAL_FILTER: {
      if (!flatten(*op.children[0], tree, keys)) { return false; }
      for (auto const& expression : op.expressions) {
        auto predicate = resolve(*expression, tree);
        if (!predicate) { return false; }
        tree.predicates.push_back(std::move(predicate));
      }
      return true;
    }
    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
      return flatten(*op.children[0], tree, keys) && flatten(*op.children[1], tree, keys);
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
      auto& join = op.Cast<duckdb::LogicalComparisonJoin>();
      if (keys && keys->cte &&
          (join.join_type == duckdb::JoinType::SEMI ||
           join.join_type == duckdb::JoinType::RIGHT_SEMI)) {
        auto const key_child = join.join_type == duckdb::JoinType::SEMI ? 1 : 0;
        if (auto distinct = match_distinct_cte_column(*join.children[key_child])) {
          if (keys->leaf || !flatten(*join.children[1 - key_child], tree, keys) || keys->leaf) {
            return false;
          }
          auto const id                  = add_keys(tree, *keys, *join.children[key_child]);
          keys->cte_index                = distinct->cte;
          keys->cte_column               = distinct->column;
          tree.columns[distinct->output] = column(distinct->type, canonical(id, 0));
          return add_conditions(join, tree);
        }
      }
      if (keys && keys->dedup_ref && join.join_type == duckdb::JoinType::SEMI &&
          join.children[1]->type == LogicalOperatorType::LOGICAL_CTE_REF) {
        auto const& ref = join.children[1]->Cast<duckdb::LogicalCTERef>();
        if (keys->cte_index && ref.cte_index == *keys->cte_index && !ref.is_recurring &&
            ref.correlated_columns == 0) {
          if (keys->leaf || !flatten(*join.children[0], tree, keys) || keys->leaf) { return false; }
          auto const id = add_keys(tree, *keys, *join.children[1]);
          for (std::size_t i = 0; i < ref.chunk_types.size(); ++i) {
            tree.columns[ColumnBinding(ref.table_index, ProjectionIndex(i))] =
              column(ref.chunk_types[i], canonical(id, i));
          }
          return add_conditions(join, tree);
        }
      }
      if (join.join_type != duckdb::JoinType::INNER) { return add_opaque(op, tree); }
      return flatten(*op.children[0], tree, keys) && flatten(*op.children[1], tree, keys) &&
             add_conditions(join, tree);
    }
    default: return add_opaque(op, tree);
  }
}

std::optional<scan_source> capture_scan_source(duckdb::ClientContext& context,
                                               duckdb::LogicalGet const& scan)
{
  if (scan.extra_info.sample_options) { return std::nullopt; }
  try {
    auto view = sirius::op::scan::capture_bound_read_view(scan, context);
    if (!view.identity || !sirius::op::scan::same_selector(view, view)) { return std::nullopt; }
    return scan_source{scan.function.GetName(),
                       scan.returned_types,
                       scan.names,
                       std::move(view.identity),
                       view.selector_evidence_required,
                       std::move(view.logical_selector_evidence)};
  } catch (std::exception const&) {
    return std::nullopt;
  }
}

std::size_t scan_source::hash() const noexcept
{
  return identity ? static_cast<std::size_t>(identity->fingerprint.hash) : 0;
}

bool scan_source::operator==(scan_source const& other) const
{
  if (!identity || !other.identity ||
      identity->fingerprint.hash != other.identity->fingerprint.hash ||
      function_name != other.function_name || returned_types != other.returned_types ||
      names != other.names || !(identity->fingerprint == other.identity->fingerprint)) {
    return false;
  }
  // Matches sirius::op::scan::same_selector.
  if (!selector_evidence_required && !other.selector_evidence_required) { return true; }
  return logical_selector_evidence && other.logical_selector_evidence &&
         *logical_selector_evidence == *other.logical_selector_evidence;
}

/// Whether two scans read the same view of the same source. This is the identity the transparent
/// execution path itself compares between plans (`capture_bound_read_view`), which a table
/// function's own bind-data equality does not reliably provide (parquet's does not, even for a
/// scan against itself). Reads of the same files can still select different rows, such as two
/// Iceberg snapshots with different deletes, so their selector evidence must match too; a sampled
/// scan (`TABLESAMPLE`) draws rows at random and never matches.
bool same_source(duckdb::ClientContext& context,
                 duckdb::LogicalGet const& a,
                 duckdb::LogicalGet const& b)
{
  if (a.extra_info.sample_options || b.extra_info.sample_options ||
      a.function.GetName() != b.function.GetName() || a.returned_types != b.returned_types ||
      a.names != b.names) {
    return false;
  }
  auto const source_a = capture_scan_source(context, a);
  if (!source_a) { return false; }
  auto const source_b = capture_scan_source(context, b);
  return source_b && *source_a == *source_b;
}

/// Whether two leaves produce the same rows: scans of one view, or scans of one CTE.
bool same_rows(duckdb::ClientContext& context, leaf const& a, leaf const& b)
{
  if (a.kind != b.kind) { return false; }
  if (a.kind == leaf_kind::scan) {
    return same_source(context, a.op->Cast<duckdb::LogicalGet>(), b.op->Cast<duckdb::LogicalGet>());
  }
  if (a.kind != leaf_kind::cte_ref) { return false; }
  auto const& ref_a = a.op->Cast<duckdb::LogicalCTERef>();
  auto const& ref_b = b.op->Cast<duckdb::LogicalCTERef>();
  return ref_a.cte_index == ref_b.cte_index && ref_a.chunk_types == ref_b.chunk_types;
}

std::vector<ColumnBinding> columns_read(Expression const& expression)
{
  std::vector<ColumnBinding> read;
  duckdb::ExpressionIterator::VisitExpressionClass(
    expression, ExpressionClass::BOUND_COLUMN_REF, [&](Expression const& ref) {
      read.push_back(binding_of(ref));
    });
  return read;
}

bool visit_lambda_children(Expression const& expression,
                           absl::FunctionRef<bool(Expression const&)> visit)
{
  switch (expression.GetExpressionClass()) {
    case ExpressionClass::BOUND_LAMBDA: {
      // DuckDB's expression iterator does not enter a lambda, though equality and copy traverse
      // both its body and its captures.
      auto const& lambda = expression.Cast<duckdb::BoundLambdaExpression>();
      return visit(*lambda.LambdaExpr()) &&
             std::ranges::all_of(lambda.Captures(),
                                 [&](auto const& capture) { return visit(*capture); });
    }
    case ExpressionClass::BOUND_FUNCTION: {
      // A lambda function also keeps its body in its bind data. In this DuckDB the function's
      // `BoundLambdaExpression` child holds the same body, so this is a defensive fallback for a
      // plan whose lambda lives only in bind data.
      auto const& function = expression.Cast<duckdb::BoundFunctionExpression>();
      auto const* lambda =
        dynamic_cast<duckdb::LambdaFunctionData const*>(function.BindInfo().get());
      if (lambda != nullptr) {
        auto const body = lambda->GetLambdaExpression();
        if (body && !visit(*body)) { return false; }
      }
      return true;
    }
    default: return true;
  }
}

namespace {

/// Whether flat-tree equality declines @p value: either DuckDB's expression equality treats it as
/// equal to a constant that behaves differently, or it is a positive floating-point zero outside a
/// direct comparison (@p directly_compared is false).
[[nodiscard]] bool is_declined_constant(duckdb::Value const& value, bool directly_compared)
{
  using duckdb::LogicalTypeId;
  // Only floats and intervals can be declined, and a VARIANT may hold either.
  auto const may_be_declined = [](LogicalType const& type) {
    auto const id = type.id();
    return id == LogicalTypeId::FLOAT || id == LogicalTypeId::DOUBLE ||
           id == LogicalTypeId::INTERVAL || id == LogicalTypeId::VARIANT;
  };
  auto const& type = value.type();
  if (value.IsNull() || !duckdb::TypeVisitor::Contains(type, may_be_declined)) { return false; }
  auto const declined_float = [directly_compared](auto const x) {
    return std::isnan(x) || (x == 0 && (!directly_compared || std::signbit(x)));
  };
  switch (type.id()) {
    case LogicalTypeId::FLOAT: return declined_float(value.GetValue<float>());
    case LogicalTypeId::DOUBLE: return declined_float(value.GetValue<double>());
    // A top-level interval compares exactly.
    case LogicalTypeId::INTERVAL: return false;
    // A nested value compares its floats and intervals by value, so `-0.0` equals `0.0` there and
    // an interval of 1 month equals one of 30 days. A VARIANT is declined whatever it holds.
    default: return true;
  }
}

/// Visit every child expression that `ExpressionIterator::EnumerateChildren` skips but
/// `Expression::Equals` still compares: lambda bodies/captures and optional-filter inner
/// expressions. Stops early as soon as @p visit returns false.
[[nodiscard]] bool visit_hidden_children(Expression const& expression,
                                         absl::FunctionRef<bool(Expression const&)> visit)
{
  if (!visit_lambda_children(expression, visit)) { return false; }
  // An optional filter keeps its condition in bind data, which DuckDB's equality compares.
  if (auto const optional_child = duckdb::ExpressionFilter::GetOptionalFilterChild(expression);
      optional_child && !visit(*optional_child)) {
    return false;
  }
  return true;
}

/// Visit every child expression that `Expression::Equals` inspects (hidden children plus
/// `ExpressionIterator::EnumerateChildren`). Stops early as soon as @p visit returns false.
[[nodiscard]] bool visit_all_children(Expression const& expression,
                                      absl::FunctionRef<bool(Expression const&)> visit)
{
  if (!visit_hidden_children(expression, visit)) { return false; }
  bool keep_going = true;
  duckdb::ExpressionIterator::EnumerateChildren(
    expression, [&](Expression const& child) { keep_going = keep_going && visit(child); });
  return keep_going;
}

/// Whether @p expression holds a declined constant anywhere, lambda bodies included.
[[nodiscard]] bool holds_declined_constant(Expression const& expression,
                                           bool directly_compared = false)
{
  if (expression.GetExpressionClass() == ExpressionClass::BOUND_CONSTANT) {
    return is_declined_constant(expression.Cast<duckdb::BoundConstantExpression>().GetValue(),
                                directly_compared);
  }
  if (!visit_hidden_children(
        expression, [](Expression const& child) { return !holds_declined_constant(child); })) {
    return true;
  }
  bool const compared = duckdb::BoundComparisonExpression::IsComparison(expression);
  bool found          = false;
  duckdb::ExpressionIterator::EnumerateChildren(expression, [&](Expression const& child) {
    found = found || holds_declined_constant(child, compared);
  });
  return found;
}

/// Whether @p expression can throw when evaluated, including inside standalone
/// `BoundLambdaExpression` nodes/captures and optional filter wrappers that `Expression::CanThrow`
/// does not traverse.
[[nodiscard]] bool can_throw_anywhere(Expression const& expression)
{
  // Call `Expression::CanThrow` once per root rather than on every enumerated child (which would
  // be O(N^2) because `Expression::CanThrow` already walks `EnumerateChildren`), then scan for
  // hidden subtrees it skips.
  if (expression.CanThrow()) { return true; }
  bool found       = false;
  auto const check = [&](Expression const& child) {
    if (can_throw_anywhere(child)) {
      found = true;
      return false;
    }
    return true;
  };
  auto const walk = [&](auto const& self, Expression const& node) -> void {
    if (found || !visit_hidden_children(node, check)) { return; }
    duckdb::ExpressionIterator::EnumerateChildren(
      node, [&](Expression const& child) { self(self, child); });
  };
  walk(walk, expression);
  return found;
}

/// Whether @p a and @p b, already known to be equal (`Expression::Equals`), keep the same operand
/// order at every node whose DuckDB equality ignores child order (`BoundConjunctionExpression`).
[[nodiscard]] bool same_operand_order(Expression const& a, Expression const& b)
{
  if (a.GetExpressionClass() == ExpressionClass::BOUND_CONJUNCTION) {
    auto const& a_children = a.Cast<duckdb::BoundConjunctionExpression>().GetChildren();
    auto const& b_children = b.Cast<duckdb::BoundConjunctionExpression>().GetChildren();
    if (a_children.size() != b_children.size()) { return false; }
    for (std::size_t i = 0; i < a_children.size(); ++i) {
      if (!a_children[i]->Equals(*b_children[i]) ||
          !same_operand_order(*a_children[i], *b_children[i])) {
        return false;
      }
    }
    return true;
  }

  std::vector<Expression const*> a_children;
  std::vector<Expression const*> b_children;
  auto const collect = [](std::vector<Expression const*>& out) {
    return [&](Expression const& child) {
      out.push_back(&child);
      return true;
    };
  };
  (void)visit_all_children(a, collect(a_children));
  (void)visit_all_children(b, collect(b_children));
  if (a_children.size() != b_children.size()) { return false; }
  for (std::size_t i = 0; i < a_children.size(); ++i) {
    if (!same_operand_order(*a_children[i], *b_children[i])) { return false; }
  }
  return true;
}

}  // namespace

/// Equal, holding no declined constant, and in the same operand order if either can throw (see the
/// header).
bool same_expression(Expression const& a, Expression const& b)
{
  if (!a.Equals(b) || holds_declined_constant(a) || holds_declined_constant(b)) { return false; }
  return !(can_throw_anywhere(a) || can_throw_anywhere(b)) || same_operand_order(a, b);
}

/// The same expression, or the same comparison with its operands swapped (see the header).
bool same_predicate(Expression const& a, Expression const& b)
{
  using duckdb::BoundComparisonExpression;
  if (same_expression(a, b)) { return true; }
  if (!BoundComparisonExpression::IsComparison(a) || !BoundComparisonExpression::IsComparison(b) ||
      b.GetExpressionType() != duckdb::FlipComparisonExpression(a.GetExpressionType())) {
    return false;
  }
  auto const& fa      = a.Cast<duckdb::BoundFunctionExpression>();
  auto const& fb      = b.Cast<duckdb::BoundFunctionExpression>();
  auto const& a_left  = BoundComparisonExpression::Left(fa);
  auto const& a_right = BoundComparisonExpression::Right(fa);
  auto const& b_left  = BoundComparisonExpression::Left(fb);
  auto const& b_right = BoundComparisonExpression::Right(fb);
  if (!a_left.Equals(b_right) || !a_right.Equals(b_left) || holds_declined_constant(a) ||
      holds_declined_constant(b)) {
    return false;
  }
  return !(can_throw_anywhere(a) || can_throw_anywhere(b)) ||
         (same_operand_order(a_left, b_right) && same_operand_order(a_right, b_left));
}

/// `x = y` between two plain columns.
std::optional<std::pair<ColumnBinding, ColumnBinding>> column_equality(Expression const& predicate)
{
  using duckdb::BoundComparisonExpression;
  if (predicate.GetExpressionType() != ExpressionType::COMPARE_EQUAL ||
      !BoundComparisonExpression::IsComparison(predicate)) {
    return std::nullopt;
  }
  auto const& comparison = predicate.Cast<duckdb::BoundFunctionExpression>();
  auto const& lhs        = BoundComparisonExpression::Left(comparison);
  auto const& rhs        = BoundComparisonExpression::Right(comparison);
  if (!is_column(lhs) || !is_column(rhs)) { return std::nullopt; }
  return std::pair{binding_of(lhs), binding_of(rhs)};
}

namespace {

/// Leaf columns joined by `=` predicates into classes of columns that must all be equal.
class equality_classes {
 public:
  void join(ColumnBinding a, ColumnBinding b)
  {
    auto const root_a = find(a);
    auto const root_b = find(b);
    parent_[root_a]   = root_b;
  }

  [[nodiscard]] bool same(ColumnBinding a, ColumnBinding b) { return find(a) == find(b); }

 private:
  ColumnBinding find(ColumnBinding column)
  {
    parent_.emplace(column, column);
    // Path halving: each column visited on the way up is pointed at its grandparent.
    for (auto* parent = &parent_.at(column); !(*parent == column); parent = &parent_.at(column)) {
      *parent = parent_.at(*parent);
      column  = *parent;
    }
    return column;
  }

  duckdb::column_binding_map_t<ColumnBinding> parent_;
};

/// A tree's predicates split into its equalities between two different columns and the rest.
struct split_predicates {
  std::vector<std::pair<ColumnBinding, ColumnBinding>> equalities;
  std::vector<Expression const*> others;
};

split_predicates split(std::span<unique_ptr<Expression> const> predicates)
{
  split_predicates result;
  for (auto const& predicate : predicates) {
    // `x = x` is no edge between classes: it only rejects a NULL `x`, so it compares as a filter.
    if (auto const equality = column_equality(*predicate);
        equality && !(equality->first == equality->second)) {
      result.equalities.push_back(*equality);
    } else {
      result.others.push_back(predicate.get());
    }
  }
  return result;
}

/// Whether every edge of @p edges joins two columns that @p classes already holds as equal.
bool implied_by(std::span<std::pair<ColumnBinding, ColumnBinding> const> edges,
                equality_classes& classes)
{
  return std::ranges::all_of(
    edges, [&](auto const& edge) { return classes.same(edge.first, edge.second); });
}

equality_classes classes_of(std::span<std::pair<ColumnBinding, ColumnBinding> const> edges)
{
  equality_classes classes;
  for (auto const& [x, y] : edges) {
    classes.join(x, y);
  }
  return classes;
}

/// Whether @p a and @p b pair up one to one under `same_predicate`. A predicate repeated in one
/// list must be repeated as often in the other, which is stricter than needed but never wrong.
bool same_multiset(std::span<Expression const* const> a, std::span<Expression const* const> b)
{
  return a.size() == b.size() && match_predicates(a, b).has_value();
}

/// For each leaf of @p b, the one leaf of @p a reading the same rows, when that is a bijection of
/// scans.
std::optional<std::vector<std::size_t>> match_leaves(duckdb::ClientContext& context,
                                                     flat_tree const& a,
                                                     flat_tree const& b)
{
  auto const is_scan = [](leaf const& l) { return l.kind == leaf_kind::scan; };
  if (a.leaves.size() != b.leaves.size() || !std::ranges::all_of(a.leaves, is_scan) ||
      !std::ranges::all_of(b.leaves, is_scan)) {
    return std::nullopt;
  }
  std::vector<std::size_t> leaf_of(b.leaves.size());
  std::vector<bool> taken(a.leaves.size(), false);
  for (std::size_t i = 0; i < b.leaves.size(); ++i) {
    std::optional<std::size_t> match;
    for (std::size_t j = 0; j < a.leaves.size(); ++j) {
      if (!same_rows(context, a.leaves[j], b.leaves[i])) { continue; }
      if (match) { return std::nullopt; }
      match = j;
    }
    if (!match || taken[*match]) { return std::nullopt; }
    taken[*match] = true;
    leaf_of[i]    = *match;
  }
  return leaf_of;
}

}  // namespace

/// Each tree is the product of its leaves filtered by the conjunction of its predicates. Matched
/// leaves read the same rows, so the products are equal, and the conjunctions are equivalent:
/// a filter keeps a row only when its predicate is TRUE, and a conjunction of `=` between plain
/// columns is TRUE exactly when every column of each class is non-NULL and equal to the others,
/// whichever spanning set of equalities states it. The other predicates are matched one to one.
std::optional<std::vector<std::size_t>> same_relation(duckdb::ClientContext& context,
                                                      flat_tree const& a,
                                                      flat_tree const& b)
{
  auto leaf_of = match_leaves(context, a, b);
  if (!leaf_of) { return std::nullopt; }
  std::vector<unique_ptr<Expression>> b_predicates;
  b_predicates.reserve(b.predicates.size());
  for (auto const& predicate : b.predicates) {
    b_predicates.push_back(remap_leaves(*predicate, *leaf_of));
  }
  auto const split_a = split(a.predicates);
  auto const split_b = split(b_predicates);
  auto classes_a     = classes_of(split_a.equalities);
  auto classes_b     = classes_of(split_b.equalities);
  if (!implied_by(split_a.equalities, classes_b) || !implied_by(split_b.equalities, classes_a) ||
      !same_multiset(split_a.others, split_b.others)) {
    return std::nullopt;
  }
  return leaf_of;
}

unique_ptr<Expression> remap_leaves(Expression const& expression,
                                    std::span<std::size_t const> leaf_of)
{
  auto copy = expression.Copy();
  duckdb::ExpressionIterator::VisitExpressionClassMutable(
    copy, ExpressionClass::BOUND_COLUMN_REF, [&](unique_ptr<Expression>& ref) {
      auto& column       = ref->Cast<duckdb::BoundColumnRefExpression>();
      auto const binding = column.Binding();
      if (binding.table_index.index >= leaf_of.size()) {
        throw sirius::internal_exception("remap_leaves: leaf ordinal out of range");
      }
      column.BindingMutable() =
        ColumnBinding(TableIndex(leaf_of[binding.table_index.index]), binding.column_index);
    });
  return copy;
}

bool optional_filters_covered(flat_tree const& supplier,
                              std::size_t supplier_leaf,
                              flat_tree const& user,
                              std::size_t user_leaf)
{
  auto const& offered = user.leaves.at(user_leaf).optional_filters;
  return std::ranges::all_of(
    supplier.leaves.at(supplier_leaf).optional_filters, [&](unique_ptr<Expression> const& filter) {
      // An optional filter reads only its own leaf's columns: name them as the user's leaf.
      auto on_user_leaf = filter->Copy();
      duckdb::ExpressionIterator::VisitExpressionClassMutable(
        on_user_leaf, ExpressionClass::BOUND_COLUMN_REF, [&](unique_ptr<Expression>& ref) {
          auto& column            = ref->Cast<duckdb::BoundColumnRefExpression>();
          column.BindingMutable() = canonical(user_leaf, column.Binding().column_index);
        });
      return std::ranges::any_of(offered, [&](unique_ptr<Expression> const& other) {
        return same_predicate(*on_user_leaf, *other);
      });
    });
}

bool can_throw(flat_tree const& tree)
{
  auto const throws = [](unique_ptr<Expression> const& expression) {
    return expression->CanThrow();
  };
  return std::ranges::any_of(tree.predicates, throws) ||
         std::ranges::any_of(tree.columns,
                             [&](auto const& column) { return throws(column.second); });
}

namespace {

void collect_optional_terms(Expression const& expr, std::vector<Expression const*>& out)
{
  if (duckdb::ExpressionFilter::IsRootOptionalExpression(expr)) {
    out.push_back(&expr);
    return;
  }
  if (expr.GetExpressionType() == ExpressionType::CONJUNCTION_AND) {
    for (auto const& child : expr.Cast<duckdb::BoundConjunctionExpression>().GetChildren()) {
      collect_optional_terms(*child, out);
    }
  }
}

bool contains_optional_term(Expression const& expr)
{
  if (duckdb::ExpressionFilter::IsRootOptionalExpression(expr)) { return true; }
  if (expr.GetExpressionType() != ExpressionType::CONJUNCTION_AND) { return false; }
  return std::ranges::any_of(
    expr.Cast<duckdb::BoundConjunctionExpression>().GetChildren(),
    [](unique_ptr<Expression> const& child) { return contains_optional_term(*child); });
}

void filter_optional_terms(unique_ptr<Expression> expr,
                           std::span<Expression const* const> allowed_optionals,
                           duckdb::vector<unique_ptr<Expression>>& out)
{
  if (duckdb::ExpressionFilter::IsRootOptionalExpression(*expr)) {
    if (std::ranges::any_of(allowed_optionals, [&](Expression const* other) {
          return same_expression(*expr, *other);
        })) {
      out.push_back(std::move(expr));
    }
    return;
  }
  if (expr->GetExpressionType() != ExpressionType::CONJUNCTION_AND) {
    out.push_back(std::move(expr));
    return;
  }
  for (auto& child : expr->Cast<duckdb::BoundConjunctionExpression>().GetChildrenMutable()) {
    filter_optional_terms(std::move(child), allowed_optionals, out);
  }
}

}  // namespace

void intersect_optional_filters(duckdb::LogicalGet& kept_get, duckdb::LogicalGet const& dropped_get)
{
  std::vector<ProjectionIndex> columns_with_optionals;
  for (auto const& entry : kept_get.table_filters) {
    if (entry.Filter().filter_type != duckdb::TableFilterType::EXPRESSION_FILTER) { continue; }
    auto const& expr_filter = entry.Filter().Cast<duckdb::ExpressionFilter>();
    if (expr_filter.expr && contains_optional_term(*expr_filter.expr)) {
      columns_with_optionals.push_back(entry.GetIndex());
    }
  }
  if (columns_with_optionals.empty()) { return; }

  std::unordered_map<duckdb::idx_t, std::vector<Expression const*>> dropped_by_base;
  for (auto const& entry : dropped_get.table_filters) {
    if (entry.Filter().filter_type != duckdb::TableFilterType::EXPRESSION_FILTER) { continue; }
    auto const base = base_column(dropped_get, entry.GetIndex().GetIndex());
    if (!base) { continue; }
    auto const& expr_filter = entry.Filter().Cast<duckdb::ExpressionFilter>();
    if (expr_filter.expr) { collect_optional_terms(*expr_filter.expr, dropped_by_base[*base]); }
  }

  for (auto const col_idx : columns_with_optionals) {
    auto const base = base_column(kept_get, col_idx.GetIndex());
    std::span<Expression const* const> allowed;
    if (base) {
      if (auto const it = dropped_by_base.find(*base); it != dropped_by_base.end()) {
        allowed = it->second;
      }
    }
    auto& expr_filter = kept_get.table_filters.GetFilterByColumnIndexMutable(col_idx)
                          .Cast<duckdb::ExpressionFilter>();
    duckdb::vector<unique_ptr<Expression>> surviving;
    filter_optional_terms(std::move(expr_filter.expr), allowed, surviving);
    if (surviving.empty()) {
      kept_get.table_filters.RemoveFilterByColumnIndex(col_idx);
    } else if (surviving.size() == 1) {
      expr_filter.expr = std::move(surviving[0]);
    } else {
      auto conj =
        duckdb::make_uniq<duckdb::BoundConjunctionExpression>(ExpressionType::CONJUNCTION_AND);
      conj->GetChildrenMutable() = std::move(surviving);
      expr_filter.expr           = std::move(conj);
    }
  }
}

}  // namespace sirius::planner::flat
