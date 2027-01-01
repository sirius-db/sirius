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

#include "planner/scalar_aggregate_merge.hpp"

#include "cudf/cudf_utils.hpp"
#include "duckdb/optimizer/column_binding_replacer.hpp"
#include "duckdb/planner/binder.hpp"
#include "duckdb/planner/expression/bound_aggregate_expression.hpp"
#include "duckdb/planner/expression/bound_columnref_expression.hpp"
#include "duckdb/planner/expression/bound_conjunction_expression.hpp"
#include "duckdb/planner/expression/bound_reference_expression.hpp"
#include "duckdb/planner/expression_iterator.hpp"
#include "duckdb/planner/operator/logical_aggregate.hpp"
#include "duckdb/planner/operator/logical_cross_product.hpp"
#include "duckdb/planner/operator/logical_filter.hpp"
#include "duckdb/planner/operator/logical_projection.hpp"
#include "expression/ast/from_duckdb.hpp"
#include "expression/ast/node.hpp"
#include "helper/type_conversions.hpp"
#include "log/logging.hpp"
#include "planner/aggregate_binding.hpp"
#include "planner/early_plan_rewrite.hpp"
#include "planner/sirius_plan_flat_tree.hpp"

#include <algorithm>
#include <optional>
#include <set>
#include <span>
#include <utility>
#include <vector>

namespace sirius::planner {

namespace {

using duckdb::ColumnBinding;
using duckdb::Expression;
using duckdb::ExpressionType;
using duckdb::idx_t;
using duckdb::LogicalOperator;
using duckdb::LogicalOperatorType;
using duckdb::ProjectionIndex;
using duckdb::TableIndex;
using duckdb::unique_ptr;

using namespace early;  // NOLINT(google-build-using-namespace)

unique_ptr<Expression> conjunction(ExpressionType type, expressions terms)
{
  return duckdb::BoundConjunctionExpression::Create(type, std::move(terms));
}

/// An aggregate without GROUP BY below one operand of a cross product, over the columns of its
/// scans.
struct candidate {
  std::size_t operand;
  duckdb::LogicalAggregate* aggregate;
  flat::flat_tree input;
  expressions predicates;  ///< The conjunction that selects its rows, constants folded
  expressions aggregates;  ///< Its aggregates, their arguments resolved and folded
  flat::flat_tree output;  ///< The operand's columns over the aggregate, which is leaf 0
};

std::optional<candidate> candidate_at(duckdb::ClientContext& context,
                                      LogicalOperator& operand,
                                      std::size_t ordinal)
{
  auto* op = &operand;
  while (op->type == LogicalOperatorType::LOGICAL_PROJECTION) {
    op = op->children[0].get();
  }
  if (op->type != LogicalOperatorType::LOGICAL_AGGREGATE_AND_GROUP_BY) { return std::nullopt; }
  auto& aggregate = op->Cast<duckdb::LogicalAggregate>();
  if (!aggregate.groups.empty() || !aggregate.grouping_sets.empty() ||
      !aggregate.grouping_functions.empty() || aggregate.expressions.empty()) {
    return std::nullopt;
  }
  operand.ResolveOperatorTypes();
  candidate found{ordinal, &aggregate, {}, {}, {}, {}};
  if (!flat::flatten(*aggregate.children[0], found.input, nullptr) ||
      !std::ranges::all_of(found.input.leaves, is_plain_scan) ||
      !flat::flatten(operand, found.output, nullptr) || found.output.leaves.size() != 1) {
    return std::nullopt;
  }

  for (auto& predicate : found.input.predicates) {
    found.predicates.push_back(std::move(predicate));
  }
  duckdb::LogicalFilter::SplitPredicates(found.predicates);
  // A merged aggregate computes its arguments and FILTER clauses for rows that the other
  // aggregates select, on which they may throw.
  for (auto& predicate : found.predicates) {
    fold_constants(context, predicate);
    if (predicate->CanThrow()) { return std::nullopt; }
  }
  for (auto const& expression : aggregate.expressions) {
    auto const& original = expression->Cast<duckdb::BoundAggregateExpression>();
    if (original.GetFilter() || !supports_aggregate_filter(original)) { return std::nullopt; }
    auto copy = original.Copy();
    for (auto& argument : copy->Cast<duckdb::BoundAggregateExpression>().GetChildrenMutable()) {
      argument = flat::resolve(*argument, found.input);
      if (!argument) { return std::nullopt; }
      fold_constants(context, argument);
      if (argument->CanThrow()) { return std::nullopt; }
    }
    found.aggregates.push_back(std::move(copy));
  }
  return found;
}

/// Name the scans of @p from as the scans they match in the candidate it may be merged into.
void rename_leaves(candidate& from, std::span<std::size_t const> leaf_of)
{
  for (auto* const list : {&from.predicates, &from.aggregates}) {
    for (auto& expression : *list) {
      expression = flat::remap_leaves(*expression, leaf_of);
    }
  }
  std::vector<flat::leaf> leaves(leaf_of.size());
  for (std::size_t i = 0; i < leaf_of.size(); ++i) {
    leaves[leaf_of[i]] = std::move(from.input.leaves[i]);
  }
  from.input.leaves = std::move(leaves);
}

/// Whether the GPU evaluates @p predicate in a scan's filter and in a projection. Below its own
/// aggregate it may take neither: DuckDB turns a lone `starts_with` into a range, but not an OR of
/// two, and a scan filters columns of types that it cannot output.
bool runs_on_gpu(Expression const& predicate)
{
  bool native_columns = true;
  auto copy           = predicate.Copy();
  duckdb::ExpressionIterator::VisitExpressionClassMutable(
    copy, duckdb::ExpressionClass::BOUND_COLUMN_REF, [&](unique_ptr<Expression>& ref) {
      auto const type = ref->GetReturnType();
      native_columns  = native_columns && sirius::get_cudf_type(sirius::from_duckdb(type));
      ref             = duckdb::make_uniq<duckdb::BoundReferenceExpression>(type, 0);
    });
  return native_columns && sirius::ast::from_duckdb(*copy) != nullptr;
}

/// What the merged aggregate filters its rows by.
struct merged_filters {
  expressions below;             ///< Conditions on every row it reads
  std::vector<expressions> own;  ///< Per aggregate, the conditions the others do not share
};

/// The filters of @p group merged, or nullopt when it should not be.
///
/// The aggregates' own conditions must each read one scan: a join condition that only some of them
/// have would leave the merged input a cross product. And they must restrict the same columns. The
/// row groups that one aggregate's condition skips are read when another one needs them, and with
/// conditions on different columns nothing could be skipped at all.
std::optional<merged_filters> merge_filters(std::span<candidate const* const> group)
{
  merged_filters merged;
  for (auto const& predicate : group[0]->predicates) {
    if (!contains(merged.below, *predicate) && std::ranges::all_of(group, [&](auto const* one) {
          return contains(one->predicates, *predicate);
        })) {
      merged.below.push_back(predicate->Copy());
    }
  }
  std::optional<std::set<leaf_column>> restricted;
  for (auto const* one : group) {
    auto& own = merged.own.emplace_back();
    std::set<leaf_column> columns;
    for (auto const& predicate : one->predicates) {
      if (contains(merged.below, *predicate)) { continue; }
      auto const read = columns_of(*predicate);
      if (read.empty() || read.begin()->first != read.rbegin()->first || !runs_on_gpu(*predicate)) {
        return std::nullopt;
      }
      if (read.size() == 1) { columns.insert(*read.begin()); }
      own.push_back(predicate->Copy());
    }
    if (columns.empty() && !own.empty()) { return std::nullopt; }
    if (restricted && *restricted != columns) { return std::nullopt; }
    restricted = std::move(columns);
  }

  // Skip the rows that no aggregate selects, column by column. The FILTER clauses decide alone
  // which rows count, so these filters may keep too many rows, and the exact one, the OR of all the
  // aggregates' conditions, cost more than it saved: 30 s instead of 18 s for TPC-DS q28 at
  // SF30000.
  for (auto const& column : *restricted) {
    expressions alternatives;
    for (auto const& own : merged.own) {
      expressions terms;
      for (auto const& predicate : own) {
        if (columns_of(*predicate) == std::set{column}) { terms.push_back(predicate->Copy()); }
      }
      auto term = conjunction(ExpressionType::CONJUNCTION_AND, std::move(terms));
      if (!contains(alternatives, *term)) { alternatives.push_back(std::move(term)); }
    }
    merged.below.push_back(conjunction(ExpressionType::CONJUNCTION_OR, std::move(alternatives)));
  }
  return merged;
}

/// The operands of the cross products at and below @p node.
void collect_operands(unique_ptr<LogicalOperator>& node,
                      std::vector<unique_ptr<LogicalOperator>*>& operands)
{
  if (node->type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT) {
    operands.push_back(&node);
    return;
  }
  for (auto& child : node->children) {
    collect_operands(child, operands);
  }
}

using merged_columns = duckdb::column_binding_map_t<unique_ptr<Expression>>;

struct merger {
  duckdb::ClientContext& context;
  duckdb::Binder& binder;
  LogicalOperator& plan;
  std::size_t merged = 0;

  void visit(unique_ptr<LogicalOperator>& node)
  {
    if (node->type != LogicalOperatorType::LOGICAL_CROSS_PRODUCT) {
      for (auto& child : node->children) {
        visit(child);
      }
      return;
    }
    std::vector<unique_ptr<LogicalOperator>*> operands;
    collect_operands(node, operands);
    for (auto* const operand : operands) {
      visit(*operand);
    }
    merge_operands(node, operands);
  }

  void merge_operands(unique_ptr<LogicalOperator>& node,
                      std::vector<unique_ptr<LogicalOperator>*> const& operands)
  {
    std::vector<candidate> candidates;
    for (std::size_t i = 0; i < operands.size(); ++i) {
      if (auto found = candidate_at(context, **operands[i], i)) {
        candidates.push_back(std::move(*found));
      }
    }
    if (candidates.size() < 2) { return; }
    node->ResolveOperatorTypes();
    auto const types   = node->types;
    auto const columns = node->GetColumnBindings();
    merged_columns values;
    std::vector<bool> taken(candidates.size(), false);
    for (std::size_t i = 0; i < candidates.size(); ++i) {
      if (taken[i]) { continue; }
      std::vector<candidate const*> group{&candidates[i]};
      std::optional<merged_filters> filters;
      for (std::size_t j = i + 1; j < candidates.size(); ++j) {
        if (taken[j]) { continue; }
        auto const leaf_of = flat::match_leaves(context, candidates[i].input, candidates[j].input);
        if (!leaf_of) { continue; }
        rename_leaves(candidates[j], *leaf_of);
        group.push_back(&candidates[j]);
        if (auto with_j = merge_filters(group)) {
          filters  = std::move(with_j);
          taken[j] = true;
        } else {
          group.pop_back();
        }
      }
      if (filters) { apply(operands, group, std::move(*filters), values); }
    }
    if (values.empty()) { return; }

    // The operators above may hold positions of the cross product's columns, as a join's projection
    // map does. A projection keeps every column in its place.
    auto const index = binder.GenerateTableIndex();
    duckdb::ColumnBindingReplacer replacer;
    expressions outputs;
    for (std::size_t i = 0; i < columns.size(); ++i) {
      auto const merged_value = values.find(columns[i]);
      outputs.push_back(merged_value == values.end() ? flat::column(types[i], columns[i])
                                                     : std::move(merged_value->second));
      replacer.replacement_bindings.emplace_back(columns[i],
                                                 ColumnBinding(index, ProjectionIndex(i)));
    }
    unique_ptr<LogicalOperator> rest;
    for (auto* const operand : operands) {
      if (!*operand) { continue; }
      rest = rest ? duckdb::LogicalCrossProduct::Create(std::move(rest), std::move(*operand))
                  : std::move(*operand);
    }
    node = duckdb::make_uniq<duckdb::LogicalProjection>(index, std::move(outputs));
    node->children.push_back(std::move(rest));
    node->ResolveOperatorTypes();
    replacer.stop_operator = node.get();
    replacer.BuildIndex();
    replacer.VisitOperator(plan);
  }

  /// Replace the first operand of @p group by the merged aggregate and leave the others null. Adds
  /// to @p values what each column they had is over the merged aggregate.
  void apply(std::vector<unique_ptr<LogicalOperator>*> const& operands,
             std::span<candidate const* const> group,
             merged_filters filters,
             merged_columns& values)
  {
    auto const& first = *group[0];
    scan_reads scans{first.input};
    auto const read_scans = [&](unique_ptr<Expression>& expression) {
      replace_columns(expression, [&](ColumnBinding column) { return scans.read(column); });
    };

    auto const aggregate_index = binder.GenerateTableIndex();
    expressions aggregates;
    for (std::size_t m = 0; m < group.size(); ++m) {
      auto const& one   = *group[m];
      auto const offset = aggregates.size();
      for (auto const& expression : one.aggregates) {
        auto copy       = expression->Copy();
        auto& aggregate = copy->Cast<duckdb::BoundAggregateExpression>();
        for (auto& argument : aggregate.GetChildrenMutable()) {
          read_scans(argument);
        }
        if (!filters.own[m].empty()) {
          expressions terms;
          for (auto const& predicate : filters.own[m]) {
            terms.push_back(predicate->Copy());
          }
          aggregate.GetFilterMutable() =
            conjunction(ExpressionType::CONJUNCTION_AND, std::move(terms));
          read_scans(aggregate.GetFilterMutable());
        }
        aggregates.push_back(std::move(copy));
      }
      for (auto const& binding : (*operands[one.operand])->GetColumnBindings()) {
        auto value = one.output.columns.at(binding)->Copy();
        replace_columns(value, [&](ColumnBinding column) {
          return ColumnBinding(aggregate_index, ProjectionIndex(offset + column.column_index));
        });
        values[binding] = std::move(value);
      }
    }
    auto filter = duckdb::make_uniq<duckdb::LogicalFilter>();
    for (auto& predicate : filters.below) {
      read_scans(predicate);
      filter->expressions.push_back(std::move(predicate));
    }
    auto aggregate = duckdb::make_uniq<duckdb::LogicalAggregate>(
      binder.GenerateTableIndex(), aggregate_index, std::move(aggregates));

    // Everything is decided. From here on the plan changes.
    auto input = scans.take(first.aggregate->children[0]);
    if (!filter->expressions.empty()) {
      filter->children.push_back(std::move(input));
      input = std::move(filter);
    }
    aggregate->children.push_back(std::move(input));
    for (auto const* one : group.subspan(1)) {
      operands[one->operand]->reset();
    }
    *operands[first.operand] = std::move(aggregate);
    merged += group.size() - 1;
  }
};

}  // namespace

std::size_t merge_scalar_aggregates(duckdb::ClientContext& context,
                                    duckdb::Binder& binder,
                                    LogicalOperator& plan)
{
  merger pass{context, binder, plan};
  for (auto& child : plan.children) {
    pass.visit(child);
  }
  if (pass.merged > 0) {
    SIRIUS_LOG_INFO(
      "[scalar aggregate merge] Merged {} aggregate(s) into another one that reads the same tables",
      pass.merged);
  }
  return pass.merged;
}

}  // namespace sirius::planner
