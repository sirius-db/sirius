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

#include "planner/subquery_aggregate_reuse.hpp"

#include "log/logging.hpp"
#include "planner/aggregate_binding.hpp"
#include "planner/join_key_nullability.hpp"
#include "planner/sirius_plan_flat_tree.hpp"

#include <duckdb/common/exception.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/main/client_context.hpp>
#include <duckdb/optimizer/column_binding_replacer.hpp>
#include <duckdb/planner/binder.hpp>
#include <duckdb/planner/column_binding_map.hpp>
#include <duckdb/planner/expression/bound_aggregate_expression.hpp>
#include <duckdb/planner/expression/bound_cast_expression.hpp>
#include <duckdb/planner/expression/bound_columnref_expression.hpp>
#include <duckdb/planner/expression/bound_constant_expression.hpp>
#include <duckdb/planner/expression/bound_lambda_expression.hpp>
#include <duckdb/planner/expression/bound_operator_expression.hpp>
#include <duckdb/planner/expression_iterator.hpp>
#include <duckdb/planner/logical_operator_visitor.hpp>
#include <duckdb/planner/operator/logical_aggregate.hpp>
#include <duckdb/planner/operator/logical_comparison_join.hpp>
#include <duckdb/planner/operator/logical_get.hpp>
#include <duckdb/planner/operator/logical_projection.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace sirius::planner {
namespace {

using duckdb::ColumnBinding;
using duckdb::Expression;
using duckdb::idx_t;
using duckdb::JoinType;
using duckdb::LogicalAggregate;
using duckdb::LogicalComparisonJoin;
using duckdb::LogicalOperator;
using duckdb::LogicalOperatorType;
using duckdb::LogicalProjection;
using duckdb::LogicalType;
using duckdb::LogicalTypeId;
using duckdb::ProjectionIndex;
using duckdb::unique_ptr;

using binding_set = duckdb::column_binding_set_t;
/// A binding to the expression it stands for, over the bindings below it.
using binding_map = duckdb::column_binding_map_t<unique_ptr<Expression>>;

template <std::ranges::input_range Range, class Value>
[[nodiscard]] bool contains(Range const& range, Value const& value)
{
  return std::ranges::find(range, value) != std::ranges::end(range);
}

/// A plain column reference of this query level (depth 0), else nullopt.
[[nodiscard]] std::optional<ColumnBinding> column_ref(Expression const& expression)
{
  if (expression.GetExpressionClass() != duckdb::ExpressionClass::BOUND_COLUMN_REF) {
    return std::nullopt;
  }
  auto const& ref = expression.Cast<duckdb::BoundColumnRefExpression>();
  if (ref.Depth() != 0) { return std::nullopt; }
  return ref.Binding();
}

[[nodiscard]] bool is_equality(duckdb::JoinCondition const& condition)
{
  return condition.IsComparison() &&
         condition.GetComparisonType() == duckdb::ExpressionType::COMPARE_EQUAL;
}

/// Whether `a = b` holds only for identical values of @p type, so that one may stand for the
/// other. It does not for floating point (`-0.0 = 0.0`), intervals (`1 month = 30 days`), times
/// with a time zone, or collated text.
[[nodiscard]] bool equality_is_identity(LogicalType const& type)
{
  switch (type.id()) {
    case LogicalTypeId::BOOLEAN:
    case LogicalTypeId::TINYINT:
    case LogicalTypeId::SMALLINT:
    case LogicalTypeId::INTEGER:
    case LogicalTypeId::BIGINT:
    case LogicalTypeId::HUGEINT:
    case LogicalTypeId::UTINYINT:
    case LogicalTypeId::USMALLINT:
    case LogicalTypeId::UINTEGER:
    case LogicalTypeId::UBIGINT:
    case LogicalTypeId::UHUGEINT:
    case LogicalTypeId::DECIMAL:
    case LogicalTypeId::DATE:
    case LogicalTypeId::TIME:
    case LogicalTypeId::TIMESTAMP:
    case LogicalTypeId::TIMESTAMP_SEC:
    case LogicalTypeId::TIMESTAMP_MS:
    case LogicalTypeId::TIMESTAMP_NS:
    case LogicalTypeId::TIMESTAMP_TZ:
    case LogicalTypeId::UUID:
    case LogicalTypeId::BLOB: return true;
    case LogicalTypeId::VARCHAR: return duckdb::StringType::GetCollation(type).empty();
    default: return false;
  }
}

[[nodiscard]] bool reads_any(Expression const& expression, binding_set const& bindings)
{
  return std::ranges::any_of(flat::columns_read(expression),
                             [&](ColumnBinding const& b) { return bindings.contains(b); });
}

/// A copy of @p expression with each column that @p definitions defines replaced by its definition.
[[nodiscard]] unique_ptr<Expression> inlined(Expression const& expression,
                                             binding_map const& definitions)
{
  auto copy = expression.Copy();
  duckdb::ExpressionIterator::VisitExpressionClassMutable(
    copy, duckdb::ExpressionClass::BOUND_COLUMN_REF, [&](unique_ptr<Expression>& ref) {
      auto const found = definitions.find(flat::binding_of(*ref));
      if (found != definitions.end()) { ref = found->second->Copy(); }
    });
  return copy;
}

/// One GROUP BY of every group, without grouping functions.
[[nodiscard]] bool groups_once(LogicalAggregate const& aggregate)
{
  auto const& sets = aggregate.grouping_sets;
  return aggregate.grouping_functions.empty() &&
         (sets.empty() || (sets.size() == 1 && sets[0].size() == aggregate.groups.size()));
}

//===----------MATCH----------===//
/// Simplified plan shapes. The IN join can be SEMI or RIGHT_SEMI.
///
/// BEFORE
/// A: Aggregate with f(value)
///   P: projections, filters and inner joins
///     J: Inner join of L and X on key = probe key
///       L: key, value
///       X: inner joins and filters
///         IN semi join on probe key
///           Input rows tested by IN
///           S: Subquery grouped by key over T, the same rows as L, with partial f(value)
///
/// AFTER
/// A: Aggregate combining the carried partials
///   P: the same, reading the probe key where it read L's key
///     X: the same, carrying the partials
///       IN join converted to an inner join on the probe key
///         Input rows tested by IN
///         S: the same, with the partials it lacked appended
///
/// The subquery emits at most one row per key, so the converted join emits each qualifying probe
/// row with non-NULL keys once. Each such row joined, in J, every row of L with its key. S's
/// partials for that key cover exactly those rows, so A combines per kept row what it aggregated
/// per joined row. Nothing on P reads L other than through its key, whose rows equal the probe
/// key, so P keeps or drops each row of X as it did its joined rows.

/// An operator and the index of its child that a path continues into.
struct path_step {
  LogicalOperator* op = nullptr;
  std::size_t child   = 0;
};

/// A child of a binary join.
enum class join_side : std::uint8_t { LEFT, RIGHT };

[[nodiscard]] constexpr join_side opposite(join_side side)
{
  return side == join_side::LEFT ? join_side::RIGHT : join_side::LEFT;
}

/// The position of @p side among a join's children.
[[nodiscard]] constexpr std::size_t child_index(join_side side)
{
  return side == join_side::LEFT ? 0 : 1;
}

/// One condition of the outer join J.
struct key_pair {
  ColumnBinding l;  ///< L's key column
  ColumnBinding p;  ///< The probe key: the column of X it equals
  LogicalType type;
};

struct outer_join {
  LogicalComparisonJoin* join = nullptr;
  join_side l_side            = join_side::LEFT;
  std::vector<key_pair> keys;
};

/// @p join as J with L on @p l_side: an INNER join whose every condition is `=` between plain
/// columns of one type, each column used once.
[[nodiscard]] std::optional<outer_join> match_outer_join(LogicalComparisonJoin& join,
                                                         join_side l_side)
{
  bool const l_left = l_side == join_side::LEFT;
  if (join.join_type != JoinType::INNER || join.conditions.empty()) { return std::nullopt; }
  std::vector<key_pair> keys;
  for (auto const& condition : join.conditions) {
    if (!is_equality(condition)) { return std::nullopt; }
    auto const& l_operand = l_left ? condition.GetLHS() : condition.GetRHS();
    auto const& p_operand = l_left ? condition.GetRHS() : condition.GetLHS();
    auto const l          = column_ref(l_operand);
    auto const p          = column_ref(p_operand);
    if (!l || !p || l_operand.GetReturnType() != p_operand.GetReturnType() ||
        std::ranges::any_of(keys, [&](key_pair const& k) { return k.l == *l || k.p == *p; })) {
      return std::nullopt;
    }
    keys.push_back({.l = *l, .p = *p, .type = l_operand.GetReturnType()});
  }
  return outer_join{.join = &join, .l_side = l_side, .keys = std::move(keys)};
}

struct semi_join_on_keys {
  /// From X's root down to `semi`, top-down: FILTERs, INNER joins and PROJECTIONs; each step names
  /// the child that contains the semi join.
  std::vector<path_step> to_semi;
  LogicalComparisonJoin* semi = nullptr;
  /// The child of `semi` that holds the subquery: right for SEMI, left for RIGHT_SEMI.
  join_side subquery_side = join_side::RIGHT;
  /// Per outer key: the subquery column the semi join compares its probe key with.
  std::vector<ColumnBinding> subquery_keys;
};

/// The columns @p projection passes on as @p columns, or nullopt when one of their slots is not a
/// plain column.
[[nodiscard]] std::optional<std::vector<ColumnBinding>> columns_below(
  LogicalProjection const& projection, std::span<ColumnBinding const> columns)
{
  std::vector<ColumnBinding> below;
  for (auto const& column : columns) {
    auto const index = column.column_index.GetIndex();
    if (column.table_index != projection.table_index || index >= projection.expressions.size()) {
      return std::nullopt;
    }
    auto const ref = column_ref(*projection.expressions[index]);
    if (!ref) { return std::nullopt; }
    below.push_back(*ref);
  }
  return below;
}

/// Whether @p op can receive fewer rows while preserving volatile or fallible evaluation.
[[nodiscard]] bool can_skip_input_rows(LogicalOperator const& op)
{
  bool safe = true;
  duckdb::LogicalOperatorVisitor::EnumerateExpressions(
    op, [&](unique_ptr<Expression> const* expression) {
      safe = safe && !(*expression)->IsVolatile() && !(*expression)->CanThrow();
    });
  return safe;
}

/// @p join as the membership join: one equality (plain or null-safe) between plain columns per
/// outer key, each comparing a different probe key, named @p probes on the semi join's returned
/// side, with the subquery.
[[nodiscard]] std::optional<semi_join_on_keys> match_semi(LogicalComparisonJoin& join,
                                                          std::span<ColumnBinding const> probes,
                                                          std::vector<path_step> to_semi)
{
  // A SEMI join returns its left child, a RIGHT_SEMI join its right child; the condition's left
  // operand always refers to the left child (also after `convert_mark_joins` flips one).
  bool const right_semi = join.join_type == JoinType::RIGHT_SEMI;
  if (join.conditions.size() != probes.size()) { return std::nullopt; }
  std::vector<std::optional<ColumnBinding>> subquery_keys(probes.size());
  bool has_null_safe_key = false;
  for (auto const& condition : join.conditions) {
    if (!condition.IsComparison()) { return std::nullopt; }
    auto const comparison = condition.GetComparisonType();
    if (comparison != duckdb::ExpressionType::COMPARE_EQUAL &&
        comparison != duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
      return std::nullopt;
    }
    has_null_safe_key |= comparison == duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM;
    auto const returned = column_ref(right_semi ? condition.GetRHS() : condition.GetLHS());
    auto const subquery = column_ref(right_semi ? condition.GetLHS() : condition.GetRHS());
    auto const probe    = std::ranges::find(probes, returned);
    if (!subquery || probe == probes.end()) { return std::nullopt; }
    auto& slot = subquery_keys[static_cast<std::size_t>(probe - probes.begin())];
    if (slot) { return std::nullopt; }
    slot = *subquery;
  }
  // The replacement rejects NULL keys before these operators instead of at the removed join.
  if (has_null_safe_key && std::ranges::any_of(to_semi, [](path_step const& step) {
        return !can_skip_input_rows(*step.op);
      })) {
    return std::nullopt;
  }
  semi_join_on_keys result{.to_semi       = std::move(to_semi),
                           .semi          = &join,
                           .subquery_side = right_semi ? join_side::LEFT : join_side::RIGHT,
                           .subquery_keys = {}};
  for (auto const& key : subquery_keys) {
    result.subquery_keys.push_back(*key);
  }
  return result;
}

/// From @p top, through FILTERs, INNER comparison joins and PROJECTIONs that pass the probe keys on
/// as plain columns, the SEMI or RIGHT_SEMI join on the probe keys of @p keys.
[[nodiscard]] std::optional<semi_join_on_keys> find_semi(LogicalOperator& top,
                                                         std::span<key_pair const> keys)
{
  std::vector<ColumnBinding> probes;
  for (auto const& key : keys) {
    probes.push_back(key.p);
  }
  std::vector<path_step> to_semi;
  LogicalOperator* current = &top;
  while (true) {
    switch (current->type) {
      case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
        auto& join = current->Cast<LogicalComparisonJoin>();
        if (join.join_type == JoinType::SEMI || join.join_type == JoinType::RIGHT_SEMI) {
          return match_semi(join, probes, std::move(to_semi));
        }
        if (join.join_type != JoinType::INNER) { return std::nullopt; }
        break;
      }
      case LogicalOperatorType::LOGICAL_PROJECTION: {
        auto below = columns_below(current->Cast<LogicalProjection>(), probes);
        if (!below) { return std::nullopt; }
        probes = std::move(*below);
        break;
      }
      case LogicalOperatorType::LOGICAL_FILTER: break;
      default: return std::nullopt;
    }
    auto const child = std::ranges::find_if(current->children, [&](unique_ptr<LogicalOperator>& c) {
      auto const bindings = c->GetColumnBindings();
      return std::ranges::all_of(probes,
                                 [&](ColumnBinding const& p) { return contains(bindings, p); });
    });
    if (child == current->children.end()) { return std::nullopt; }
    to_semi.push_back(
      {.op = current, .child = static_cast<std::size_t>(child - current->children.begin())});
    current = child->get();
  }
}

struct grouped_subquery {
  /// From the semi join's subquery child down to `aggregate`, top-down.
  std::vector<LogicalOperator*> to_subquery;
  LogicalAggregate* aggregate = nullptr;
  /// Per outer key: the group of `aggregate` it is compared with.
  std::vector<idx_t> group_of;
};

/// From @p top, through PROJECTIONs that pass the keys on as plain columns and FILTERs, an
/// aggregate grouped by exactly the columns @p keys name.
[[nodiscard]] std::optional<grouped_subquery> match_subquery(LogicalOperator& top,
                                                             std::vector<ColumnBinding> keys)
{
  std::vector<LogicalOperator*> to_subquery;
  LogicalOperator* current = &top;
  while (current->type == LogicalOperatorType::LOGICAL_PROJECTION ||
         current->type == LogicalOperatorType::LOGICAL_FILTER) {
    if (current->type == LogicalOperatorType::LOGICAL_PROJECTION) {
      auto below = columns_below(current->Cast<LogicalProjection>(), keys);
      if (!below) { return std::nullopt; }
      keys = std::move(*below);
    }
    to_subquery.push_back(current);
    current = current->children[0].get();
  }
  if (current->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) { return std::nullopt; }
  auto& aggregate = current->Cast<LogicalAggregate>();
  if (aggregate.groups.size() != keys.size() || !groups_once(aggregate)) { return std::nullopt; }
  std::vector<idx_t> group_of;
  for (auto const& key : keys) {
    auto const group = key.column_index.GetIndex();
    if (key.table_index != aggregate.group_index || group >= aggregate.groups.size() ||
        contains(group_of, group)) {
      return std::nullopt;
    }
    group_of.push_back(group);
  }
  return grouped_subquery{.to_subquery = std::move(to_subquery),
                          .aggregate   = &aggregate,
                          .group_of    = std::move(group_of)};
}

/// L and T flattened, and for each leaf of L the leaf of T that reads the same rows.
struct same_rows_proof {
  flat::flat_tree l;
  flat::flat_tree t;
  std::vector<std::size_t> t_leaf_of;
};

[[nodiscard]] std::optional<same_rows_proof> prove_same_rows(duckdb::ClientContext& context,
                                                             LogicalOperator& l,
                                                             LogicalOperator& t)
{
  same_rows_proof proof;
  if (!flat::flatten(l, proof.l, nullptr) || !flat::flatten(t, proof.t, nullptr)) {
    return std::nullopt;
  }
  // Removing L must preserve errors from its projections and predicates.
  if (flat::can_throw(proof.l)) { return std::nullopt; }
  auto leaf_of = flat::same_relation(context, proof.t, proof.l);
  if (!leaf_of) { return std::nullopt; }
  proof.t_leaf_of = std::move(*leaf_of);
  return proof;
}

/// @p expression, over L's columns, as an expression over T's leaf columns, or null.
[[nodiscard]] unique_ptr<Expression> in_t_terms(Expression const& expression,
                                                same_rows_proof const& proof)
{
  auto over_l = flat::resolve(expression, proof.l);
  return over_l ? flat::remap_leaves(*over_l, proof.t_leaf_of) : nullptr;
}

/// Whether each outer key is the column S groups the probe key's match by.
[[nodiscard]] bool same_keys(outer_join const& join,
                             grouped_subquery const& subquery,
                             same_rows_proof const& proof)
{
  for (std::size_t j = 0; j < join.keys.size(); ++j) {
    auto const& key = join.keys[j];
    auto const l    = in_t_terms(*flat::column(key.type, key.l), proof);
    auto const t    = flat::resolve(*subquery.aggregate->groups[subquery.group_of[j]], proof.t);
    if (!l || !t || !flat::same_expression(*l, *t)) { return false; }
  }
  return true;
}

/// A projection slot on P that reads L other than through its keys. Only A's aggregates read it,
/// and those are replaced, so it becomes a NULL.
struct dead_slot {
  LogicalProjection* projection = nullptr;
  idx_t slot                    = 0;
};

/// What P reads of L.
struct path_reads {
  std::vector<dead_slot> dead;
  /// Each projection slot on P as an expression over the bindings J and P's other inputs emit.
  binding_map definitions;
};

/// The columns L emits.
[[nodiscard]] binding_set l_columns_of(outer_join const& join)
{
  binding_set l_columns;
  for (auto const& binding : join.join->children[child_index(join.l_side)]->GetColumnBindings()) {
    l_columns.insert(binding);
  }
  return l_columns;
}

/// Checks that P, and A's groups, read L only through its keys, and only keys whose equality is
/// identity, so that the probe key can stand for them. Volatile expressions are declined: they
/// would be evaluated once per row of X rather than once per joined row.
[[nodiscard]] std::optional<path_reads> read_path(LogicalAggregate const& outer,
                                                  std::span<path_step const> path,
                                                  outer_join const& join)
{
  auto const l_columns = l_columns_of(join);
  binding_set keys;
  for (auto const& key : join.keys) {
    keys.insert(key.l);
  }
  binding_set other_columns;
  for (auto const& binding : l_columns) {
    if (!keys.contains(binding)) { other_columns.insert(binding); }
  }
  // Where a path expression reads a key directly, the probe key takes its place.
  bool substitutes      = false;
  auto const reads_keys = [&](Expression const& raw) {
    substitutes = substitutes || reads_any(raw, keys);
  };

  path_reads reads;
  bool ok = true;
  for (auto const& step : path.subspan(1) | std::views::reverse) {
    auto& op = *step.op;
    duckdb::LogicalOperatorVisitor::EnumerateExpressions(
      op, [&](unique_ptr<Expression>* expression) { ok = ok && !(*expression)->IsVolatile(); });
    if (!ok) { return std::nullopt; }
    if (op.type != LogicalOperatorType::LOGICAL_PROJECTION) {
      duckdb::LogicalOperatorVisitor::EnumerateExpressions(
        op, [&](unique_ptr<Expression>* expression) {
          ok = ok && !reads_any(*inlined(**expression, reads.definitions), other_columns);
          reads_keys(**expression);
        });
      if (!ok) { return std::nullopt; }
      continue;
    }
    auto& projection = op.Cast<LogicalProjection>();
    for (idx_t i = 0; i < projection.expressions.size(); ++i) {
      auto definition = inlined(*projection.expressions[i], reads.definitions);
      if (reads_any(*definition, other_columns)) {
        // Replacing this slot with NULL would suppress errors raised by the projection.
        if (projection.expressions[i]->CanThrow()) { return std::nullopt; }
        reads.dead.push_back({.projection = &projection, .slot = i});
      } else {
        reads_keys(*projection.expressions[i]);
      }
      reads.definitions[ColumnBinding(projection.table_index, ProjectionIndex(i))] =
        std::move(definition);
    }
  }
  for (auto const& group : outer.groups) {
    if (group->IsVolatile() || reads_any(*inlined(*group, reads.definitions), other_columns)) {
      return std::nullopt;
    }
    reads_keys(*group);
  }
  if (substitutes && !std::ranges::all_of(
                       join.keys, [](key_pair const& k) { return equality_is_identity(k.type); })) {
    return std::nullopt;
  }
  return reads;
}

/// An aggregate A can compute from per-key partials of the same kind in S.
enum class partial_kind { SUM, COUNT, COUNT_STAR, MIN, MAX };

constexpr std::array all_partial_kinds{partial_kind::SUM,
                                       partial_kind::COUNT,
                                       partial_kind::COUNT_STAR,
                                       partial_kind::MIN,
                                       partial_kind::MAX};

/// The name a partial of @p kind is bound by.
[[nodiscard]] constexpr char const* name_of(partial_kind kind)
{
  switch (kind) {
    case partial_kind::SUM: return "sum";
    case partial_kind::COUNT: return "count";
    case partial_kind::COUNT_STAR: return "count_star";
    case partial_kind::MIN: return "min";
    case partial_kind::MAX: return "max";
  }
  return "";
}

/// The aggregate A combines per-key partials of @p kind with: counts add up.
[[nodiscard]] constexpr char const* combiner_of(partial_kind kind)
{
  switch (kind) {
    case partial_kind::SUM:
    case partial_kind::COUNT:
    case partial_kind::COUNT_STAR: return "sum";
    case partial_kind::MIN: return "min";
    case partial_kind::MAX: return "max";
  }
  return "";
}

[[nodiscard]] constexpr std::size_t arity_of(partial_kind kind)
{
  return kind == partial_kind::COUNT_STAR ? 0 : 1;
}

/// The partial DuckDB's aggregate @p name computes. `sum_no_overflow`, which DuckDB picks when
/// statistics rule out overflow, computes the same sum.
[[nodiscard]] std::optional<partial_kind> partial_named(std::string_view name)
{
  if (name == "sum_no_overflow") { return partial_kind::SUM; }
  auto const found = std::ranges::find(
    all_partial_kinds, name, [](partial_kind kind) { return std::string_view(name_of(kind)); });
  if (found == all_partial_kinds.end()) { return std::nullopt; }
  return *found;
}

/// A plain aggregate: no DISTINCT, FILTER, ORDER BY or exported state.
[[nodiscard]] duckdb::BoundAggregateExpression const* plain_aggregate(Expression const& expression)
{
  if (expression.GetExpressionClass() != duckdb::ExpressionClass::BOUND_AGGREGATE) {
    return nullptr;
  }
  auto const& aggregate = expression.Cast<duckdb::BoundAggregateExpression>();
  if (aggregate.IsDistinct() || aggregate.GetFilter() || aggregate.GetOrderBys() ||
      aggregate.StateExportMode() != duckdb::AggregateStateExportMode::NONE) {
    return nullptr;
  }
  return &aggregate;
}

[[nodiscard]] std::optional<partial_kind> kind_of(duckdb::BoundAggregateExpression const& aggregate)
{
  auto const name  = std::string(aggregate.Function().GetName());
  auto const& args = aggregate.GetChildren();
  auto const kind  = partial_named(name);
  if (!kind || args.size() != arity_of(*kind)) { return std::nullopt; }
  if (*kind == partial_kind::SUM &&
      sum_blocker(args[0]->GetReturnType(), sum_grouping::MULTIPLE_KEYS_PER_GROUP)) {
    return std::nullopt;
  }
  return kind;
}

/// One of A's aggregates, with its argument over T's leaf columns (null for `count_star`).
struct outer_aggregate {
  partial_kind kind{};
  unique_ptr<Expression> argument;
};

/// A's aggregates, when each is of a kind S's partials combine into and reads only L.
[[nodiscard]] std::optional<std::vector<outer_aggregate>> match_aggregates(
  LogicalAggregate const& outer,
  outer_join const& join,
  path_reads const& reads,
  same_rows_proof const& proof)
{
  auto const l_columns = l_columns_of(join);
  std::vector<outer_aggregate> aggregates;
  for (auto const& expression : outer.expressions) {
    auto const* aggregate = plain_aggregate(*expression);
    auto const kind       = aggregate ? kind_of(*aggregate) : std::nullopt;
    if (!kind) { return std::nullopt; }
    outer_aggregate result{.kind = *kind, .argument = nullptr};
    if (!aggregate->GetChildren().empty()) {
      auto const argument = inlined(*aggregate->GetChildren()[0], reads.definitions);
      if (!std::ranges::all_of(flat::columns_read(*argument),
                               [&](ColumnBinding const& b) { return l_columns.contains(b); })) {
        return std::nullopt;
      }
      result.argument = in_t_terms(*argument, proof);
      if (!result.argument) { return std::nullopt; }
    }
    aggregates.push_back(std::move(result));
  }
  return aggregates;
}

/// Matched operators, the proof that L and T hold the same rows, and what A aggregates.
struct reuse_match {
  LogicalAggregate* outer = nullptr;
  /// From A down to J's parent, top-down; the last step's child is J.
  std::vector<path_step> path;
  outer_join join;
  semi_join_on_keys semi;
  grouped_subquery subquery;
  same_rows_proof proof;
  path_reads reads;
  std::vector<outer_aggregate> aggregates;
};

[[nodiscard]] std::optional<reuse_match> match_join(duckdb::ClientContext& context,
                                                    LogicalAggregate& outer,
                                                    std::span<path_step const> path,
                                                    LogicalComparisonJoin& candidate,
                                                    join_side l_side)
{
  auto join = match_outer_join(candidate, l_side);
  if (!join) { return std::nullopt; }
  auto semi = find_semi(*candidate.children[child_index(opposite(l_side))], join->keys);
  if (!semi) { return std::nullopt; }
  auto subquery =
    match_subquery(*semi->semi->children[child_index(semi->subquery_side)], semi->subquery_keys);
  if (!subquery) { return std::nullopt; }
  auto proof = prove_same_rows(
    context, *candidate.children[child_index(l_side)], *subquery->aggregate->children[0]);
  if (!proof || !same_keys(*join, *subquery, *proof)) { return std::nullopt; }
  auto reads = read_path(outer, path, *join);
  if (!reads) { return std::nullopt; }
  auto aggregates = match_aggregates(outer, *join, *reads, *proof);
  if (!aggregates) { return std::nullopt; }
  return reuse_match{.outer      = &outer,
                     .path       = {path.begin(), path.end()},
                     .join       = std::move(*join),
                     .semi       = std::move(*semi),
                     .subquery   = std::move(*subquery),
                     .proof      = std::move(*proof),
                     .reads      = std::move(*reads),
                     .aggregates = std::move(*aggregates)};
}

/// Tries each INNER join below A, through projections, filters, inner joins and cross products, as
/// J with L on either side. @p path ends at the step into the operator to try.
[[nodiscard]] std::optional<reuse_match> match_join_below(duckdb::ClientContext& context,
                                                          LogicalAggregate& outer,
                                                          std::vector<path_step>& path)
{
  auto& op = *path.back().op->children[path.back().child];
  switch (op.type) {
    case LogicalOperatorType::LOGICAL_COMPARISON_JOIN: {
      auto& join = op.Cast<LogicalComparisonJoin>();
      if (join.join_type != JoinType::INNER) { return std::nullopt; }
      for (auto const l_side : {join_side::LEFT, join_side::RIGHT}) {
        if (auto match = match_join(context, outer, path, join, l_side)) { return match; }
      }
      break;
    }
    case LogicalOperatorType::LOGICAL_CROSS_PRODUCT:
    case LogicalOperatorType::LOGICAL_FILTER:
    case LogicalOperatorType::LOGICAL_PROJECTION: break;
    default: return std::nullopt;
  }
  for (std::size_t child = 0; child < op.children.size(); ++child) {
    path.push_back({.op = &op, .child = child});
    if (auto match = match_join_below(context, outer, path)) { return match; }
    path.pop_back();
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<reuse_match> match_reuse(duckdb::ClientContext& context,
                                                     LogicalAggregate& outer)
{
  if (!groups_once(outer) || outer.expressions.empty()) { return std::nullopt; }
  std::vector<path_step> path{{.op = &outer, .child = 0}};
  return match_join_below(context, outer, path);
}

//===----------PREPARE----------===//

/// Append references to the carried partials to a projection.
struct projection_append {
  LogicalProjection* projection = nullptr;
  std::vector<unique_ptr<Expression>> refs;
};

/// Re-points a filter or join's child projection map after its child's output changed, and adds the
/// carried columns to it. Map entries are positions in the child's output, so entries are remapped
/// by column binding; entries for L's columns, which nothing reads any more, are dropped.
struct projection_map_extension {
  LogicalOperator* op = nullptr;
  std::size_t child   = 0;
  /// The child's output before the rewrite; empty when the map is empty (it then emits every child
  /// column, the carried ones included).
  duckdb::vector<ColumnBinding> child_bindings_before;
  /// The columns to add, as the child emits them.
  std::vector<ColumnBinding> carried;
};

/// Sets the converted semi join's subquery-side projection map to emit only the carried partials,
/// pruning dead subquery group keys and HAVING-only aggregates.
struct projection_map_replacement {
  LogicalOperator* op = nullptr;
  std::size_t child   = 0;
  std::vector<ColumnBinding> carried;
};

using carry_step =
  std::variant<projection_append, projection_map_extension, projection_map_replacement>;

[[nodiscard]] duckdb::vector<ProjectionIndex>& projection_map_of(LogicalOperator& op,
                                                                 std::size_t child)
{
  auto map = duckdb::LogicalOperatorVisitor::GetProjectionMap(op, child);
  if (!map) {
    throw duckdb::InternalException(
      "subquery aggregate reuse: an operator on the carry path has no projection map");
  }
  return *map;
}

[[nodiscard]] projection_map_extension extend_map(LogicalOperator& op,
                                                  std::size_t child,
                                                  std::vector<ColumnBinding> carried)
{
  projection_map_extension step{
    .op = &op, .child = child, .child_bindings_before = {}, .carried = std::move(carried)};
  if (!projection_map_of(op, child).empty()) {
    step.child_bindings_before = op.children[child]->GetColumnBindings();
  }
  return step;
}

[[nodiscard]] projection_map_replacement project_only_carried(LogicalOperator& op,
                                                              std::size_t child,
                                                              std::vector<ColumnBinding> carried)
{
  return projection_map_replacement{.op = &op, .child = child, .carried = std::move(carried)};
}

/// A partial S carries up: its expression in S, its type, and the column it is read from as the
/// carry passes each operator.
struct carried_partial {
  idx_t expression = 0;
  LogicalType type;
  ColumnBinding binding;
};

/// @p argument, over T's leaf columns, rebuilt over the columns T emits, or null when T does not
/// emit one of them.
[[nodiscard]] unique_ptr<Expression> over_t_output(Expression const& argument,
                                                   LogicalOperator& t,
                                                   flat::flat_tree const& tree)
{
  auto const outputs = t.GetColumnBindings();
  auto copy          = argument.Copy();
  bool found_all     = true;
  duckdb::ExpressionIterator::VisitExpressionClassMutable(
    copy, duckdb::ExpressionClass::BOUND_COLUMN_REF, [&](unique_ptr<Expression>& ref) {
      auto const wanted = flat::binding_of(*ref);
      auto const output = std::ranges::find_if(outputs, [&](ColumnBinding const& b) {
        auto const column = tree.columns.find(b);
        return column != tree.columns.end() && flat::is_column(*column->second) &&
               flat::binding_of(*column->second) == wanted;
      });
      if (output == outputs.end()) {
        found_all = false;
        return;
      }
      ref = flat::column(ref->GetReturnType(), *output);
    });
  return found_all ? std::move(copy) : nullptr;
}

/// The partials A reads, each carried once, and the ones S lacks.
struct partial_plan {
  std::vector<carried_partial> carried;
  std::vector<std::size_t> partial_index_by_aggregate;
  /// Partials to append to S's expressions.
  std::vector<unique_ptr<Expression>> appended;
};

/// A partial aggregate of S: its kind and argument over T's leaf columns (null for `count_star`).
struct partial {
  partial_kind kind{};
  unique_ptr<Expression> argument;
};

/// @p expression as a partial A can combine, or nullopt.
[[nodiscard]] std::optional<partial> as_partial(Expression const& expression,
                                                flat::flat_tree const& t)
{
  auto const* aggregate = plain_aggregate(expression);
  if (!aggregate) { return std::nullopt; }
  auto const kind  = partial_named(std::string(aggregate->Function().GetName()));
  auto const& args = aggregate->GetChildren();
  if (!kind || args.size() != arity_of(*kind)) { return std::nullopt; }
  if (args.empty()) { return partial{.kind = *kind, .argument = nullptr}; }
  auto argument = flat::resolve(*args[0], t);
  if (!argument) { return std::nullopt; }
  return partial{.kind = *kind, .argument = std::move(argument)};
}

[[nodiscard]] bool contains_cast(Expression const& expression)
{
  if (duckdb::BoundCastExpression::IsCast(expression)) { return true; }
  // DuckDB's expression iterator skips lambda bodies and captures.
  if (expression.GetExpressionClass() == duckdb::ExpressionClass::BOUND_LAMBDA) {
    auto const& lambda = expression.Cast<duckdb::BoundLambdaExpression>();
    return (lambda.LambdaExpr() && contains_cast(*lambda.LambdaExpr())) ||
           std::ranges::any_of(lambda.Captures(),
                               [](auto const& capture) { return contains_cast(*capture); });
  }
  bool found = false;
  duckdb::ExpressionIterator::EnumerateChildren(
    expression, [&](Expression const& child) { found = found || contains_cast(child); });
  return found;
}

/// Finds each partial A needs among S's aggregates, or binds it to append to S. A missing partial
/// must be safe on all of T's rows, contain no casts and read only columns T emits.
[[nodiscard]] std::optional<partial_plan> plan_partials(duckdb::ClientContext& context,
                                                        reuse_match const& match)
{
  auto const& subquery = *match.subquery.aggregate;
  auto const& t        = match.proof.t;
  auto const existing  = subquery.expressions.size();
  std::vector<std::optional<partial>> partials;
  for (auto const& expression : subquery.expressions) {
    partials.push_back(as_partial(*expression, t));
  }

  partial_plan plan;
  auto const find_or_append = [&](partial_kind kind,
                                  Expression const* wanted) -> std::optional<idx_t> {
    auto const found = std::ranges::find_if(partials, [&](std::optional<partial> const& p) {
      return p && p->kind == kind &&
             (wanted ? p->argument && flat::same_expression(*p->argument, *wanted) : !p->argument);
    });
    if (found != partials.end()) { return static_cast<idx_t>(found - partials.begin()); }
    duckdb::vector<unique_ptr<Expression>> arguments;
    if (wanted) {
      // An appended partial runs before HAVING, even on groups the outer join never sees.
      if (wanted->CanThrow()) { return std::nullopt; }
      auto argument = over_t_output(*wanted, *subquery.children[0], t);
      if (!argument) { return std::nullopt; }
      arguments.push_back(std::move(argument));
    }
    auto appended = bind_builtin_aggregate(context, name_of(kind), std::move(arguments));
    // GPU casts, including some TRY_CASTs, can fail on rows HAVING would discard.
    if (contains_cast(*appended)) { return std::nullopt; }
    plan.appended.push_back(std::move(appended));
    partials.push_back(partial{.kind = kind, .argument = wanted ? wanted->Copy() : nullptr});
    return static_cast<idx_t>(partials.size() - 1);
  };
  auto const carry_index = [&](idx_t expression) {
    auto const found = std::ranges::find(plan.carried, expression, &carried_partial::expression);
    if (found != plan.carried.end()) {
      return static_cast<std::size_t>(found - plan.carried.begin());
    }
    auto const& bound = expression < existing ? subquery.expressions[expression]
                                              : plan.appended[expression - existing];
    plan.carried.push_back(carried_partial{
      .expression = expression,
      .type       = bound->GetReturnType(),
      .binding    = ColumnBinding(subquery.aggregate_index, ProjectionIndex(expression))});
    return plan.carried.size() - 1;
  };

  for (auto const& aggregate : match.aggregates) {
    auto const expression = find_or_append(aggregate.kind, aggregate.argument.get());
    if (!expression) { return std::nullopt; }
    plan.partial_index_by_aggregate.push_back(carry_index(*expression));
  }
  return plan;
}

/// The append that passes carried partials on through a projection, and the partials as the
/// projection then emits them.
struct passed_through {
  projection_append step;
  std::vector<carried_partial> carried;
};

/// Appends references to @p carried to @p projection.
[[nodiscard]] passed_through append_to(LogicalProjection& projection,
                                       std::vector<carried_partial> carried)
{
  projection_append append{.projection = &projection, .refs = {}};
  for (std::size_t k = 0; k < carried.size(); ++k) {
    append.refs.push_back(flat::column(carried[k].type, carried[k].binding));
    carried[k].binding =
      ColumnBinding(projection.table_index, ProjectionIndex(projection.expressions.size() + k));
  }
  return passed_through{.step = std::move(append), .carried = std::move(carried)};
}

[[nodiscard]] std::vector<ColumnBinding> bindings_of(std::span<carried_partial const> carried)
{
  std::vector<ColumnBinding> bindings;
  for (auto const& partial : carried) {
    bindings.push_back(partial.binding);
  }
  return bindings;
}

/// The edits that carry the partials from S up to A's child, and the partials as A's child emits
/// them.
struct carry_plan {
  /// Bottom-up from S to A's child.
  std::vector<carry_step> steps;
  std::vector<carried_partial> carried;
};

/// Plans the edits that carry @p carried, as S emits them, up to A's child.
[[nodiscard]] carry_plan plan_carry(reuse_match const& match, std::vector<carried_partial> carried)
{
  std::vector<carry_step> steps;
  auto const pass_through = [&](LogicalOperator& projection) {
    auto passed = append_to(projection.Cast<LogicalProjection>(), std::move(carried));
    steps.emplace_back(std::move(passed.step));
    carried = std::move(passed.carried);
  };
  for (auto* const op : match.subquery.to_subquery | std::views::reverse) {
    if (op->type == LogicalOperatorType::LOGICAL_FILTER) {
      steps.emplace_back(extend_map(*op, 0, bindings_of(carried)));
    } else {
      pass_through(*op);
    }
  }
  steps.emplace_back(project_only_carried(
    *match.semi.semi, child_index(match.semi.subquery_side), bindings_of(carried)));
  for (auto const& step : match.semi.to_semi | std::views::reverse) {
    if (step.op->type == LogicalOperatorType::LOGICAL_PROJECTION) {
      pass_through(*step.op);
    } else {
      steps.emplace_back(extend_map(*step.op, step.child, bindings_of(carried)));
    }
  }
  // On P, the probe keys stand for L's keys up to the first projection, which reads them.
  bool probe_keys_read = true;
  for (auto const& step : std::span(match.path).subspan(1) | std::views::reverse) {
    auto& op = *step.op;
    if (op.type == LogicalOperatorType::LOGICAL_PROJECTION) {
      pass_through(op);
      probe_keys_read = false;
      continue;
    }
    if (!duckdb::LogicalOperatorVisitor::GetProjectionMap(op, step.child)) { continue; }
    auto exposed = bindings_of(carried);
    if (probe_keys_read) {
      for (auto const& key : match.join.keys) {
        exposed.push_back(key.p);
      }
    }
    steps.emplace_back(extend_map(op, step.child, std::move(exposed)));
  }
  return carry_plan{.steps = std::move(steps), .carried = std::move(carried)};
}

/// A's results after the rewrite.
struct final_aggregates {
  /// A's new expressions, one per original aggregate.
  std::vector<unique_ptr<Expression>> aggregates;
  /// Per original aggregate, its value over A's new results, for the projection above A.
  duckdb::vector<unique_ptr<Expression>> outputs;
  /// Whether a value needs computing above A.
  bool projected = false;
};

[[nodiscard]] unique_ptr<Expression> cast_to(duckdb::ClientContext& context,
                                             unique_ptr<Expression> expression,
                                             LogicalType const& type)
{
  return duckdb::BoundCastExpression::AddCastToType(context, std::move(expression), type);
}

/// Binds the aggregates that combine the carried partials into A's results. Nullopt when one would
/// not have the type of the aggregate it replaces.
[[nodiscard]] std::optional<final_aggregates> bind_finals(duckdb::ClientContext& context,
                                                          reuse_match const& match,
                                                          partial_plan const& plan)
{
  auto const& outer = *match.outer;
  final_aggregates result;
  for (std::size_t i = 0; i < outer.expressions.size(); ++i) {
    auto const& original = *outer.expressions[i];
    auto const& partial  = plan.carried[plan.partial_index_by_aggregate[i]];
    auto const kind      = match.aggregates[i].kind;
    duckdb::vector<unique_ptr<Expression>> arguments;
    arguments.push_back(flat::column(partial.type, partial.binding));
    auto aggregate = bind_builtin_aggregate(context, combiner_of(kind), std::move(arguments));
    auto output    = flat::column(aggregate->GetReturnType(),
                               ColumnBinding(outer.aggregate_index, ProjectionIndex(i)));
    if (kind == partial_kind::COUNT || kind == partial_kind::COUNT_STAR) {
      output = cast_to(context, std::move(output), LogicalType::BIGINT);
      // Without groups, A returns one row even when no row reaches it: COUNT's 0, SUM's NULL.
      if (outer.groups.empty()) {
        auto coalesce = duckdb::make_uniq<duckdb::BoundOperatorExpression>(
          duckdb::ExpressionType::OPERATOR_COALESCE, LogicalType::BIGINT);
        coalesce->GetChildrenMutable().push_back(std::move(output));
        coalesce->GetChildrenMutable().push_back(
          duckdb::make_uniq<duckdb::BoundConstantExpression>(duckdb::Value::BIGINT(0)));
        output = std::move(coalesce);
      }
      result.projected = true;
    } else if (aggregate->GetReturnType() != original.GetReturnType()) {
      return std::nullopt;
    }
    aggregate->SetAlias(original.GetAlias());
    result.aggregates.push_back(std::move(aggregate));
    result.outputs.push_back(std::move(output));
  }
  return result;
}

/// Emits A's groups and then @p outputs, in A's column order.
[[nodiscard]] unique_ptr<LogicalProjection> project_results(
  duckdb::Binder& binder,
  LogicalAggregate const& outer,
  duckdb::vector<unique_ptr<Expression>> outputs)
{
  duckdb::vector<unique_ptr<Expression>> expressions;
  for (idx_t g = 0; g < outer.groups.size(); ++g) {
    expressions.push_back(flat::column(outer.groups[g]->GetReturnType(),
                                       ColumnBinding(outer.group_index, ProjectionIndex(g))));
  }
  for (auto& output : outputs) {
    expressions.push_back(std::move(output));
  }
  return duckdb::make_uniq<LogicalProjection>(binder.GenerateTableIndex(), std::move(expressions));
}

/// Every edit, built before the plan changes.
struct prepared_edits {
  /// Partials S lacks, appended to its expressions.
  std::vector<unique_ptr<Expression>> appended;
  /// Bottom-up from S to A's child.
  std::vector<carry_step> carry;
  /// A's new expressions.
  std::vector<unique_ptr<Expression>> finals;
  /// Above A when a final needs computing over A's results; null otherwise.
  unique_ptr<LogicalProjection> top;
};

/// Binds the partials, the finals and every reference and map change; nullopt (with the plan
/// unchanged) when one fails to bind or would change a result's type.
[[nodiscard]] std::optional<prepared_edits> prepare(duckdb::ClientContext& context,
                                                    duckdb::Binder& binder,
                                                    reuse_match const& match)
{
  try {
    auto plan = plan_partials(context, match);
    if (!plan) { return std::nullopt; }
    prepared_edits edits;
    auto carry    = plan_carry(match, std::move(plan->carried));
    edits.carry   = std::move(carry.steps);
    plan->carried = std::move(carry.carried);
    auto finals   = bind_finals(context, match, *plan);
    if (!finals) { return std::nullopt; }
    edits.appended = std::move(plan->appended);
    edits.finals   = std::move(finals->aggregates);
    if (finals->projected) {
      edits.top = project_results(binder, *match.outer, std::move(finals->outputs));
    }
    return edits;
  } catch (std::exception const& e) {
    // Nothing is mutated yet, so a bind failure only declines this rewrite.
    SIRIUS_LOG_DEBUG("[subquery aggregate reuse] declined: binding failed: {}", e.what());
    return std::nullopt;
  }
}

//===----------APPLY----------===//

/// Finds the current position of a binding. A missing binding aborts Sirius planning.
[[nodiscard]] ProjectionIndex position_of(duckdb::vector<ColumnBinding> const& bindings,
                                          ColumnBinding binding)
{
  auto const found = std::ranges::find(bindings, binding);
  if (found == bindings.end()) {
    throw duckdb::InternalException(
      "subquery aggregate reuse: a column read above is missing from its child's output");
  }
  return ProjectionIndex(static_cast<idx_t>(found - bindings.begin()));
}

void apply_step(projection_append& step)
{
  for (auto& ref : step.refs) {
    step.projection->expressions.push_back(std::move(ref));
  }
}

void apply_step(projection_map_extension& step)
{
  auto& map = projection_map_of(*step.op, step.child);
  if (map.empty()) { return; }
  auto const after = step.op->children[step.child]->GetColumnBindings();
  // DuckDB's RemapProjectionMap clears the entire map when a binding disappears.
  // Keep the surviving entries and append the carried columns.
  duckdb::vector<ProjectionIndex> kept;
  for (auto const entry : map) {
    auto const found = std::ranges::find(after, step.child_bindings_before[entry.GetIndex()]);
    if (found != after.end()) { kept.emplace_back(static_cast<idx_t>(found - after.begin())); }
  }
  for (auto const& binding : step.carried) {
    auto const position = position_of(after, binding);
    if (!contains(kept, position)) { kept.push_back(position); }
  }
  map = std::move(kept);
}

void apply_step(projection_map_replacement& step)
{
  auto& map        = projection_map_of(*step.op, step.child);
  auto const after = step.op->children[step.child]->GetColumnBindings();
  duckdb::vector<ProjectionIndex> kept;
  for (auto const& binding : step.carried) {
    auto const position = position_of(after, binding);
    if (!contains(kept, position)) { kept.push_back(position); }
  }
  map = std::move(kept);
}

/// Has P and A's groups read the probe keys where they read L's keys.
void read_probe_keys(reuse_match const& match)
{
  auto const substitute = [&](unique_ptr<Expression>& expression) {
    duckdb::ExpressionIterator::VisitExpressionClassMutable(
      expression, duckdb::ExpressionClass::BOUND_COLUMN_REF, [&](unique_ptr<Expression>& ref) {
        auto const binding = flat::binding_of(*ref);
        auto const key     = std::ranges::find(match.join.keys, binding, &key_pair::l);
        if (key != match.join.keys.end()) { ref = flat::column(key->type, key->p); }
      });
  };
  for (auto const& step : std::span(match.path).subspan(1)) {
    duckdb::LogicalOperatorVisitor::EnumerateExpressions(
      *step.op, [&](unique_ptr<Expression>* expression) { substitute(*expression); });
  }
  for (auto& group : match.outer->groups) {
    substitute(group);
  }
}

/// Applies the prepared edits and returns the removed L. @p slot holds A, under @p root. An
/// exception can leave the plan partly rewritten; the caller discards it.
[[nodiscard]] unique_ptr<LogicalOperator> apply(reuse_match const& match,
                                                prepared_edits&& edits,
                                                unique_ptr<LogicalOperator>& slot,
                                                unique_ptr<LogicalOperator>& root)
{
  auto& subquery = *match.subquery.aggregate;
  for (std::size_t i = 0; i < match.proof.l.leaves.size(); ++i) {
    auto& kept_scan = match.proof.t.leaves[match.proof.t_leaf_of[i]].op->Cast<duckdb::LogicalGet>();
    auto const& dropped_scan = match.proof.l.leaves[i].op->Cast<duckdb::LogicalGet>();
    flat::intersect_optional_filters(kept_scan, dropped_scan);
  }
  for (auto& partial : edits.appended) {
    subquery.expressions.push_back(std::move(partial));
  }
  // The removed inner join used `=` on every probe key, excluding NULL keys. Keep that
  // restriction in the replacement join even if the semi join matched NULLs.
  auto& membership_join = *match.semi.semi;
  for (auto& condition : membership_join.conditions) {
    if (condition.GetComparisonType() == duckdb::ExpressionType::COMPARE_NOT_DISTINCT_FROM) {
      replace_with_plain_equality(condition);
    }
  }
  // The subquery's keys are unique, so the INNER join emits each surviving row once.
  membership_join.join_type = JoinType::INNER;
  read_probe_keys(match);
  for (auto const& dead : match.reads.dead) {
    auto& expression = dead.projection->expressions[dead.slot];
    expression       = duckdb::make_uniq<duckdb::BoundConstantExpression>(
      duckdb::Value(expression->GetReturnType()));
  }
  // X takes J's place.
  auto& join      = *match.join.join;
  auto removed    = std::move(join.children[child_index(match.join.l_side)]);
  auto probe_side = std::move(join.children[child_index(opposite(match.join.l_side))]);
  auto& j_slot    = match.path.back().op->children[match.path.back().child];
  j_slot          = std::move(probe_side);
  // Bottom-up, so each parent finds the carried columns in its child's updated output.
  for (auto& step : edits.carry) {
    std::visit([](auto& s) { apply_step(s); }, step);
  }

  auto& outer       = *match.outer;
  auto const groups = outer.groups.size();
  auto const values = match.aggregates.size();
  outer.expressions.clear();
  for (auto& final_aggregate : edits.finals) {
    outer.expressions.push_back(std::move(final_aggregate));
  }
  if (edits.top) {
    auto const top_index = edits.top->table_index;
    if (slot->has_estimated_cardinality) {
      edits.top->SetEstimatedCardinality(slot->estimated_cardinality);
    }
    edits.top->children.push_back(std::move(slot));
    slot = std::move(edits.top);
    duckdb::ColumnBindingReplacer replacer;
    for (idx_t g = 0; g < groups; ++g) {
      replacer.replacement_bindings.emplace_back(
        ColumnBinding(outer.group_index, ProjectionIndex(g)),
        ColumnBinding(top_index, ProjectionIndex(g)));
    }
    for (idx_t i = 0; i < values; ++i) {
      replacer.replacement_bindings.emplace_back(
        ColumnBinding(outer.aggregate_index, ProjectionIndex(i)),
        ColumnBinding(top_index, ProjectionIndex(groups + i)));
    }
    replacer.stop_operator = slot.get();
    replacer.BuildIndex();
    replacer.VisitOperator(*root);
  }
  slot->ResolveOperatorTypes();
  return removed;
}

/// Reuses subquery aggregates for every aggregate in @p slot's subtree, bottom-up, and returns the
/// removed L of each reuse.
[[nodiscard]] std::vector<unique_ptr<LogicalOperator>> reuse_in_subtree(
  duckdb::ClientContext& context,
  duckdb::Binder& binder,
  unique_ptr<LogicalOperator>& root,
  unique_ptr<LogicalOperator>& slot)
{
  std::vector<unique_ptr<LogicalOperator>> removed;
  for (auto& child : slot->children) {
    std::ranges::move(reuse_in_subtree(context, binder, root, child), std::back_inserter(removed));
  }
  // match -> prepare -> apply, or no change.
  if (slot->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) { return removed; }
  auto const match = match_reuse(context, slot->Cast<LogicalAggregate>());
  if (!match) { return removed; }
  auto edits = prepare(context, binder, *match);
  if (!edits) { return removed; }
  removed.push_back(apply(*match, std::move(*edits), slot, root));
  return removed;
}

}  // namespace

std::size_t reuse_subquery_aggregates(duckdb::ClientContext& context,
                                      duckdb::Binder& binder,
                                      unique_ptr<LogicalOperator>& plan)
{
  if (!plan) { return 0; }
  auto const removed = reuse_in_subtree(context, binder, plan, plan);
  if (!removed.empty()) {
    // Verify the full plan because COUNT finalization can also replace bindings above a rewrite.
    plan->ResolveOperatorTypes();
    duckdb::ColumnBindingResolver verifier(true);
    verifier.VisitOperator(*plan);
    SIRIUS_LOG_INFO(
      "[subquery aggregate reuse] reused {} IN-subquery aggregate(s) instead of reading their "
      "rows again",
      removed.size());
  }
  return removed.size();
}

}  // namespace sirius::planner
