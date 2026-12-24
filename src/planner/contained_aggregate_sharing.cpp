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

#include "planner/contained_aggregate_sharing.hpp"

#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_comparison_join.hpp"
#include "duckdb/planner/operator/logical_cross_product.hpp"
#include "duckdb/planner/operator/logical_cteref.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_get.hpp"
#include "duckdb/planner/operator/logical_materialized_cte.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "expression/aggregate_id.hpp"
#include "log/logging.hpp"
#include "planner/aggregate_binding.hpp"
#include "planner/early_plan_rewrite.hpp"
#include "planner/sirius_plan_flat_tree.hpp"
#include "transparent/parquet_footer_statistics.hpp"

#include <algorithm>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace sirius::planner {

namespace {

using duckdb::ColumnBinding;
using duckdb::Expression;
using duckdb::idx_t;
using duckdb::LogicalOperator;
using duckdb::LogicalOperatorType;
using duckdb::ProjectionIndex;
using duckdb::TableIndex;
using duckdb::unique_ptr;
using namespace early;  // NOLINT(google-build-using-namespace)

using operator_path = std::vector<unique_ptr<LogicalOperator>*>;

/// The rows of the largest table per group of the shared aggregate, at least. A reader without
/// GROUP BY needs no hash table on its own: with 100 rows per group, sharing was up to 4.5 times
/// slower than two scans of a table in memory.
constexpr double min_rows_per_group = 1000;

/// `x IN (subquery)`, as DuckDB's binder leaves it: a MARK join, whose mark a filter above tests.
struct mark_restriction {
  duckdb::LogicalComparisonJoin* join;
  std::size_t leaf;  ///< The mark is column 0 of this leaf
  expressions keys;  ///< The left side of each join condition, over the leaf columns
};

struct candidate {
  operator_path path;  ///< The owners of the operators down to the aggregate
  flat::flat_tree input;
  std::vector<mark_restriction> marks;
  expressions predicates;
  expressions shapes;  ///< The predicates with every leaf called 0
  expressions groups;
  expressions aggregates;  ///< Its aggregates, their arguments over the leaf columns

  duckdb::LogicalAggregate& aggregate() const
  {
    return (*path.back())->Cast<duckdb::LogicalAggregate>();
  }
};

/// `flat::flatten` that also looks through the MARK joins on the way down to the scans.
bool flatten(LogicalOperator& op, candidate& into)
{
  auto& tree = into.input;
  if (op.type == LogicalOperatorType::LOGICAL_PROJECTION) {
    if (!flatten(*op.children[0], into)) { return false; }
    auto const table = op.Cast<duckdb::LogicalProjection>().table_index;
    for (std::size_t i = 0; i < op.expressions.size(); ++i) {
      auto value = flat::resolve(*op.expressions[i], tree);
      if (!value) { return false; }
      tree.columns[ColumnBinding(table, ProjectionIndex(i))] = std::move(value);
    }
    return true;
  }
  if (op.type == LogicalOperatorType::LOGICAL_FILTER) {
    if (!flatten(*op.children[0], into)) { return false; }
    for (auto const& expression : op.expressions) {
      auto predicate = flat::resolve(*expression, tree);
      if (!predicate) { return false; }
      into.predicates.push_back(std::move(predicate));
    }
    return true;
  }
  if (op.type == LogicalOperatorType::LOGICAL_COMPARISON_JOIN &&
      op.Cast<duckdb::LogicalComparisonJoin>().join_type == duckdb::JoinType::MARK) {
    auto& join = op.Cast<duckdb::LogicalComparisonJoin>();
    if (!flatten(*op.children[0], into)) { return false; }
    mark_restriction mark{&join, tree.leaves.size(), {}};
    for (auto const& condition : join.conditions) {
      if (!condition.IsComparison()) { return false; }
      auto key = flat::resolve(condition.GetLHS(), tree);
      if (!key) { return false; }
      mark.keys.push_back(std::move(key));
    }
    tree.leaves.push_back({flat::leaf_kind::opaque, &op, {}});
    tree.columns[ColumnBinding(join.mark_index, ProjectionIndex(0))] =
      flat::column(duckdb::LogicalType::BOOLEAN, flat::canonical(mark.leaf, 0));
    into.marks.push_back(std::move(mark));
    return true;
  }
  if (!flat::flatten(op, tree, nullptr)) { return false; }
  for (auto& predicate : tree.predicates) {
    into.predicates.push_back(std::move(predicate));
  }
  tree.predicates.clear();
  return true;
}

/// Whether values of @p type that group together are the same to every expression above.
bool groups_identical_values(duckdb::LogicalType const& type)
{
  switch (type.id()) {
    case duckdb::LogicalTypeId::DECIMAL:
    case duckdb::LogicalTypeId::DATE:
    case duckdb::LogicalTypeId::TIMESTAMP:
    case duckdb::LogicalTypeId::BOOLEAN: return true;
    case duckdb::LogicalTypeId::VARCHAR: return duckdb::StringType::GetCollation(type).empty();
    default: return type.IsIntegral();
  }
}

/// The aggregate that adds up the partial results of @p aggregate, or null when there is none.
char const* combining_aggregate(duckdb::BoundAggregateExpression const& aggregate)
{
  auto const id =
    sirius::from_duckdb_aggregate_name(aggregate.Function().GetName().GetIdentifierName());
  if (!id || aggregate.IsDistinct() || aggregate.GetFilter() || aggregate.GetOrderBys() ||
      aggregate.GetChildren().size() != 1) {
    return nullptr;
  }
  switch (*id) {
    case sirius::aggregate_id::sum: {
      // The partial sums of integers are HUGEINTs. When DuckDB proves a reader empty, it replaces
      // the read by an empty table of such a column, which the GPU does not support.
      auto const& type = aggregate.GetChildren()[0]->GetReturnType();
      return type.id() == duckdb::LogicalTypeId::DECIMAL &&
                 !sum_blocker(type, sum_grouping::MULTIPLE_KEYS_PER_GROUP)
               ? "sum"
               : nullptr;
    }
    case sirius::aggregate_id::min: return "min";
    case sirius::aggregate_id::max: return "max";
    default: return nullptr;
  }
}

/// Whether DuckDB may push a condition on a group of the aggregate that ends @p path below it. The
/// aggregate then reads fewer rows on its own than the shared one would.
bool may_be_filtered_by_group(operator_path const& path)
{
  auto const& aggregate = (*path.back())->Cast<duckdb::LogicalAggregate>();
  duckdb::column_binding_set_t groups;
  for (idx_t i = 0; i < aggregate.groups.size(); ++i) {
    groups.insert(ColumnBinding(aggregate.group_index, ProjectionIndex(i)));
  }
  auto const reads_group = [&](Expression const& expression) {
    return std::ranges::any_of(flat::columns_read(expression),
                               [&](auto const& binding) { return groups.contains(binding); });
  };
  for (std::size_t i = path.size() - 1; i > 0 && !groups.empty(); --i) {
    auto const& above = **path[i - 1];
    switch (above.type) {
      case LogicalOperatorType::LOGICAL_PROJECTION: {
        auto const table = above.Cast<duckdb::LogicalProjection>().table_index;
        for (idx_t column = 0; column < above.expressions.size(); ++column) {
          if (reads_group(*above.expressions[column])) {
            groups.insert(ColumnBinding(table, ProjectionIndex(column)));
          }
        }
        break;
      }
      case LogicalOperatorType::LOGICAL_FILTER:
        if (std::ranges::any_of(above.expressions,
                                [&](auto const& condition) { return reads_group(*condition); })) {
          return true;
        }
        break;
      case LogicalOperatorType::LOGICAL_WINDOW:
      case LogicalOperatorType::LOGICAL_ORDER_BY: break;
      case LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY: {
        auto const& outer = above.Cast<duckdb::LogicalAggregate>();
        for (idx_t group = 0; group < outer.groups.size(); ++group) {
          if (reads_group(*outer.groups[group])) {
            groups.insert(ColumnBinding(outer.group_index, ProjectionIndex(group)));
          }
        }
        break;
      }
      case LogicalOperatorType::LOGICAL_LIMIT: return false;
      case LogicalOperatorType::LOGICAL_COMPARISON_JOIN:
        // The right side of a MARK join is the subquery of an IN, which no condition reaches.
        return above.Cast<duckdb::LogicalComparisonJoin>().join_type != duckdb::JoinType::MARK ||
               above.children[1].get() != path[i]->get();
      default: return true;
    }
  }
  return false;
}

std::optional<candidate> candidate_at(duckdb::ClientContext& context, operator_path const& path)
{
  auto& aggregate = (*path.back())->Cast<duckdb::LogicalAggregate>();
  if (aggregate.expressions.empty() || may_be_filtered_by_group(path)) { return std::nullopt; }
  aggregate.ResolveOperatorTypes();
  candidate found{path, {}, {}, {}, {}, {}, {}};
  if (!flatten(*aggregate.children[0], found)) { return std::nullopt; }
  for (std::size_t i = 0; i < found.input.leaves.size(); ++i) {
    bool const is_mark =
      std::ranges::any_of(found.marks, [&](auto const& mark) { return mark.leaf == i; });
    if (!is_mark && !is_plain_scan(found.input.leaves[i])) { return std::nullopt; }
  }
  duckdb::LogicalFilter::SplitPredicates(found.predicates);
  for (auto const& expression : aggregate.expressions) {
    auto const& original = expression->Cast<duckdb::BoundAggregateExpression>();
    if (!combining_aggregate(original)) { return std::nullopt; }
    auto copy = flat::resolve(original, found.input);
    if (!copy) { return std::nullopt; }
    found.aggregates.push_back(std::move(copy));
  }
  for (auto const& group : aggregate.groups) {
    auto copy = flat::resolve(*group, found.input);
    if (!copy) { return std::nullopt; }
    found.groups.push_back(std::move(copy));
  }
  // The shared aggregate evaluates its input on rows that a restriction of one reader removes.
  auto const throws = [&](unique_ptr<Expression>& expression) {
    fold_constants(context, expression);
    return expression->CanThrow();
  };
  bool any = false;
  for (auto& predicate : found.predicates) {
    any = any || throws(predicate);
  }
  for (auto& group : found.groups) {
    any = any || throws(group);
  }
  for (auto& expression : found.aggregates) {
    any =
      any || throws(expression->Cast<duckdb::BoundAggregateExpression>().GetChildrenMutable()[0]);
  }
  for (auto& mark : found.marks) {
    for (auto& key : mark.keys) {
      any = any || throws(key);
    }
  }
  if (any) { return std::nullopt; }
  std::vector<std::size_t> const nameless(found.input.leaves.size(), 0);
  for (auto const& predicate : found.predicates) {
    found.shapes.push_back(flat::remap_leaves(*predicate, nameless));
  }
  return found;
}

/// The aggregates of @p node and below. Below a recursive CTE or a delim join a subplan may run
/// more than once, and below a UNION a hash join that probes a CTE read can hang.
void collect_candidates(duckdb::ClientContext& context,
                        unique_ptr<LogicalOperator>& node,
                        operator_path& path,
                        std::vector<candidate>& found)
{
  if (node->type == LogicalOperatorType::LOGICAL_RECURSIVE_CTE ||
      node->type == LogicalOperatorType::LOGICAL_DELIM_JOIN ||
      node->type == LogicalOperatorType::LOGICAL_POSITIONAL_JOIN ||
      node->type == LogicalOperatorType::LOGICAL_UNION) {
    return;
  }
  path.push_back(&node);
  if (node->type == LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) {
    if (auto candidate = candidate_at(context, path)) { found.push_back(std::move(*candidate)); }
  }
  for (auto& child : node->children) {
    collect_candidates(context, child, path, found);
  }
  path.pop_back();
}

/// The lowest operator above or at both aggregates, when a CTE around it can feed them.
unique_ptr<LogicalOperator>* slot_above(candidate const& a, candidate const& b)
{
  auto const& [shorter, longer] =
    a.path.size() < b.path.size() ? std::pair{a.path, b.path} : std::pair{b.path, a.path};
  auto const [end, other] = std::ranges::mismatch(shorter, longer);
  auto const depth        = static_cast<std::size_t>(end - shorter.begin());
  if (depth == 0) { return nullptr; }
  for (auto const* const path : {&shorter, &longer}) {
    for (std::size_t i = depth - 1; i < path->size(); ++i) {
      if ((*(*path)[i])->type == LogicalOperatorType::LOGICAL_MATERIALIZED_CTE) { return nullptr; }
    }
  }
  return shorter[depth - 1];
}

/// The aggregate both readers read: the rows of the first, grouped by what is read above them.
/// Columns are named by the leaves of the first.
struct shared_aggregate {
  expressions keys;
  expressions partials;

  idx_t key(Expression const& column) { return position(keys, column); }
  idx_t partial(Expression const& aggregate) { return position(partials, aggregate); }

 private:
  static idx_t position(expressions& list, Expression const& wanted)
  {
    auto const found = std::ranges::find_if(list, [&](auto const& one) {
      return one->GetReturnType() == wanted.GetReturnType() && flat::same_expression(*one, wanted);
    });
    idx_t const at   = found - list.begin();
    if (found == list.end()) { list.push_back(wanted.Copy()); }
    return at;
  }
};

/// The most groups @p keys can form, by the rows and the value ranges in the Parquet footers, is
/// small next to the largest table of @p input.
bool groups_repeat(expressions const& keys, flat::flat_tree const& input)
{
  double groups  = 1;
  double largest = 0;
  for (std::size_t i = 0; i < input.leaves.size(); ++i) {
    auto const& get  = input.leaves[i].op->Cast<duckdb::LogicalGet>();
    auto const count = transparent::parquet_scan_row_count(get);
    if (!count) { return false; }
    auto const rows = static_cast<double>(*count);
    largest         = std::max(largest, rows);
    double values   = 1;
    for (auto const& key : keys) {
      auto const column = flat::binding_of(*key);
      if (column.table_index.index != i) { continue; }
      auto const span = transparent::parquet_scan_value_span(get, column.column_index);
      // One more for NULL.
      values *= span ? static_cast<double>(*span) + 1 : rows;
    }
    groups *= std::max(1.0, std::min(values, rows));
  }
  return groups * min_rows_per_group <= largest;
}

struct sharer {
  duckdb::ClientContext& context;
  duckdb::Binder& binder;

  /// Share @p all, which reads every row of the common join, with @p some, which reads it under
  /// restrictions. False when @p some is not that, or when it would not pay.
  bool share(candidate& all, candidate& some)
  {
    if (!all.marks.empty() || all.input.leaves.size() > some.input.leaves.size()) { return false; }
    // MIN and MAX of a whole table may need no scan at all.
    if (std::ranges::none_of(all.aggregates, [](auto const& one) {
          return combining_aggregate(one->template Cast<duckdb::BoundAggregateExpression>()) ==
                 std::string_view{"sum"};
        })) {
      return false;
    }
    // Before the scans, whose comparison reads the list of their files.
    if (!std::ranges::all_of(all.shapes,
                             [&](auto const& shape) { return contains(some.shapes, *shape); })) {
      return false;
    }
    auto* const slot = slot_above(all, some);
    if (!slot) { return false; }

    // The leaf of `all` that each leaf of `some` reads the same rows as.
    std::vector<std::optional<std::size_t>> common(some.input.leaves.size());
    for (std::size_t i = 0; i < all.input.leaves.size(); ++i) {
      std::optional<std::size_t> match;
      for (std::size_t j = 0; j < some.input.leaves.size(); ++j) {
        if (!flat::same_rows(context, all.input.leaves[i], some.input.leaves[j])) { continue; }
        if (match || common[j]) { return false; }
        match = j;
      }
      if (!match) { return false; }
      common[*match] = i;
    }

    // Name the leaves of `some` that are not common after those of `all`.
    std::vector<std::size_t> leaf_of(some.input.leaves.size());
    flat::flat_tree extra;
    std::vector<std::optional<std::size_t>> mark_at(some.input.leaves.size());
    for (std::size_t m = 0; m < some.marks.size(); ++m) {
      mark_at[some.marks[m].leaf] = m;
    }
    std::vector<ColumnBinding> mark_columns;  // Of the leaves after those of `extra`
    for (std::size_t j = 0; j < leaf_of.size(); ++j) {
      if (common[j]) {
        leaf_of[j] = *common[j];
      } else if (!mark_at[j]) {
        leaf_of[j] = all.input.leaves.size() + extra.leaves.size();
        extra.leaves.push_back({some.input.leaves[j].kind, some.input.leaves[j].op, {}});
      }
    }
    auto const first_mark = all.input.leaves.size() + extra.leaves.size();
    for (std::size_t j = 0; j < leaf_of.size(); ++j) {
      if (!mark_at[j]) { continue; }
      leaf_of[j] = first_mark + mark_columns.size();
      mark_columns.emplace_back(some.marks[*mark_at[j]].join->mark_index, ProjectionIndex(0));
    }
    auto const rename = [&](expressions const& list) {
      expressions renamed;
      for (auto const& expression : list) {
        renamed.push_back(flat::remap_leaves(*expression, leaf_of));
      }
      return renamed;
    };
    auto const predicates = rename(some.predicates);
    if (!std::ranges::all_of(all.predicates,
                             [&](auto const& one) { return contains(predicates, *one); })) {
      return false;
    }

    shared_aggregate shared;
    scan_reads extra_scans{extra};
    auto const cte            = binder.GenerateTableIndex();
    TableIndex const reads[2] = {binder.GenerateTableIndex(), binder.GenerateTableIndex()};
    bool identical            = true;
    // An expression above the common join, over the read of the CTE that `reader` makes.
    auto const over_read = [&](unique_ptr<Expression> expression, std::size_t reader) {
      duckdb::ExpressionIterator::VisitExpressionClassMutable(
        expression, duckdb::ExpressionClass::BOUND_COLUMN_REF, [&](unique_ptr<Expression>& ref) {
          auto const column = flat::binding_of(*ref);
          auto const leaf   = column.table_index.index;
          ColumnBinding target;
          if (leaf < all.input.leaves.size()) {
            identical = identical && groups_identical_values(ref->GetReturnType());
            target    = ColumnBinding(reads[reader], ProjectionIndex(shared.key(*ref)));
          } else if (leaf < first_mark) {
            target = extra_scans.read(
              flat::canonical(leaf - all.input.leaves.size(), column.column_index));
          } else {
            target = mark_columns[leaf - first_mark];
          }
          ref = flat::column(ref->GetReturnType(), target);
        });
      return expression;
    };

    // The keys first: a partial result comes after all of them in the CTE's columns.
    expressions groups[2];
    for (auto const& group : all.groups) {
      groups[0].push_back(over_read(group->Copy(), 0));
    }
    for (auto& group : rename(some.groups)) {
      groups[1].push_back(over_read(std::move(group), 1));
    }
    auto filter = duckdb::make_uniq<duckdb::LogicalFilter>();
    for (auto const& predicate : predicates) {
      if (!contains(all.predicates, *predicate)) {
        filter->expressions.push_back(over_read(predicate->Copy(), 1));
      }
    }
    std::vector<expressions> mark_keys;
    for (auto const& mark : some.marks) {
      auto& keys = mark_keys.emplace_back();
      for (auto& key : rename(mark.keys)) {
        keys.push_back(over_read(std::move(key), 1));
      }
    }
    if (!identical || !groups_repeat(shared.keys, all.input)) { return false; }
    // Without keys the shared aggregate has a row even when the join has none, and a reader that
    // groups by a restriction's table would then return groups.
    if (shared.keys.empty() && !(all.groups.empty() && some.groups.empty())) { return false; }

    expressions combined[2];
    for (std::size_t reader = 0; reader < 2; ++reader) {
      auto const& original = (reader == 0 ? all : some).aggregate().expressions;
      auto const renamed   = reader == 0 ? expressions{} : rename(some.aggregates);
      auto const& values   = reader == 0 ? all.aggregates : renamed;
      for (std::size_t i = 0; i < values.size(); ++i) {
        // An argument that reads a restriction's table differs between the rows it pairs with.
        if (std::ranges::any_of(columns_of(*values[i]), [&](auto const& column) {
              return column.first >= all.input.leaves.size();
            })) {
          return false;
        }
        auto const& type = values[i]->GetReturnType();
        auto upper       = bind_builtin_aggregate(
          context,
          combining_aggregate(original[i]->Cast<duckdb::BoundAggregateExpression>()),
          type,
          flat::column(
            type,
            ColumnBinding(reads[reader],
                          ProjectionIndex(shared.keys.size() + shared.partial(*values[i])))));
        if (upper->GetReturnType() != original[i]->GetReturnType()) { return false; }
        upper->SetAlias(original[i]->GetAlias());
        combined[reader].push_back(std::move(upper));
      }
    }

    // The shared aggregate, over the scans of `all`.
    scan_reads scans{all.input};
    auto const over_scans = [&](unique_ptr<Expression> expression) {
      replace_columns(expression, [&](ColumnBinding column) { return scans.read(column); });
      return expression;
    };
    auto const name = "__sirius_shared_rollup_" + std::to_string(cte.index);
    duckdb::vector<duckdb::LogicalType> types;
    duckdb::vector<duckdb::Identifier> names;
    for (auto const* const list : {&shared.keys, &shared.partials}) {
      for (auto const& expression : *list) {
        names.emplace_back(name + "_" + std::to_string(types.size()));
        types.push_back(expression->GetReturnType());
      }
    }
    expressions partials;
    for (auto& partial : shared.partials) {
      partials.push_back(over_scans(std::move(partial)));
    }
    auto definition = duckdb::make_uniq<duckdb::LogicalAggregate>(
      binder.GenerateTableIndex(), binder.GenerateTableIndex(), std::move(partials));
    for (auto& key : shared.keys) {
      definition->groups.push_back(over_scans(std::move(key)));
    }
    auto below = duckdb::make_uniq<duckdb::LogicalFilter>();
    for (auto const& predicate : all.predicates) {
      below->expressions.push_back(over_scans(predicate->Copy()));
    }
    unique_ptr<LogicalOperator> inputs[2];
    for (std::size_t reader = 0; reader < 2; ++reader) {
      inputs[reader] = duckdb::make_uniq<duckdb::LogicalCTERef>(reads[reader], cte, types, names);
    }

    // Everything is decided. From here on the plan changes.
    auto const filtered = [](unique_ptr<duckdb::LogicalFilter> conditions,
                             unique_ptr<LogicalOperator> input) -> unique_ptr<LogicalOperator> {
      if (conditions->expressions.empty()) { return input; }
      conditions->children.push_back(std::move(input));
      return conditions;
    };
    // The scans of `some` first: `all` can stand inside one of its IN subqueries.
    if (!extra.leaves.empty()) {
      inputs[1] = duckdb::LogicalCrossProduct::Create(
        std::move(inputs[1]), extra_scans.take(some.aggregate().children[0]));
    }
    definition->children.push_back(
      filtered(std::move(below), scans.take(all.aggregate().children[0])));
    for (std::size_t m = 0; m < some.marks.size(); ++m) {
      auto join = take(some.aggregate().children[0], some.marks[m].join);
      for (std::size_t i = 0; i < mark_keys[m].size(); ++i) {
        some.marks[m].join->conditions[i].LeftReference() = std::move(mark_keys[m][i]);
      }
      join->children[0] = std::move(inputs[1]);
      inputs[1]         = std::move(join);
    }
    inputs[1] = filtered(std::move(filter), std::move(inputs[1]));
    for (std::size_t reader = 0; reader < 2; ++reader) {
      auto& aggregate       = (reader == 0 ? all : some).aggregate();
      aggregate.groups      = std::move(groups[reader]);
      aggregate.expressions = std::move(combined[reader]);
      aggregate.children[0] = std::move(inputs[reader]);
    }
    *slot = duckdb::make_uniq<duckdb::LogicalMaterializedCTE>(
      duckdb::Identifier(name),
      cte,
      types.size(),
      std::move(definition),
      std::move(*slot),
      duckdb::CTEMaterialize::CTE_MATERIALIZE_ALWAYS);
    (*slot)->ResolveOperatorTypes();
    return true;
  }

 private:
  /// Take @p wanted, and all below it, out of @p subtree.
  static unique_ptr<LogicalOperator> take(unique_ptr<LogicalOperator>& subtree,
                                          LogicalOperator const* wanted)
  {
    if (subtree.get() == wanted) { return std::move(subtree); }
    for (auto& child : subtree->children) {
      if (auto found = child ? take(child, wanted) : nullptr) { return found; }
    }
    return nullptr;
  }
};

/// Share the first pair found.
bool share_one(duckdb::ClientContext& context, duckdb::Binder& binder, LogicalOperator& plan)
{
  std::vector<candidate> candidates;
  operator_path path;
  for (auto& child : plan.children) {
    collect_candidates(context, child, path, candidates);
  }
  sharer pass{context, binder};
  for (std::size_t i = 0; i < candidates.size(); ++i) {
    for (std::size_t j = 0; j < candidates.size(); ++j) {
      if (i != j && pass.share(candidates[i], candidates[j])) { return true; }
    }
  }
  return false;
}

}  // namespace

std::size_t share_contained_aggregates(duckdb::ClientContext& context,
                                       duckdb::Binder& binder,
                                       LogicalOperator& plan)
{
  std::size_t shared = 0;
  // An edit moves operators that the other candidates point to, so search again after each.
  while (share_one(context, binder, plan)) {
    ++shared;
  }
  if (shared > 0) {
    SIRIUS_LOG_INFO(
      "[contained aggregate sharing] Computed {} aggregate(s) from the partial results "
      "of another one over the same tables",
      shared);
  }
  return shared;
}

}  // namespace sirius::planner
