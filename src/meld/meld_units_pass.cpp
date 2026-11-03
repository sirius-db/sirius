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

#include "meld/meld_units_pass.hpp"

#include "cudf/cudf_utils.hpp"
#include "duckdb/main/config.hpp"
#include "log/logging.hpp"
#include "meld/meld_grouped_aggregate.hpp"
#include "meld/meld_plan_writer.hpp"
#include "meld/meld_ungrouped_aggregate.hpp"
#include "meld/meld_unit.hpp"
#include "op/sirius_physical_filter.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_grouped_aggregate_merge.hpp"
#include "op/sirius_physical_projection.hpp"
#include "op/sirius_physical_result_collector.hpp"
#include "op/sirius_physical_ungrouped_aggregate.hpp"
#include "op/sirius_physical_ungrouped_aggregate_merge.hpp"

#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace sirius::meld {

namespace {

using op::SiriusPhysicalOperatorType;

/// Whether @p op's batches are its declared columns, in their native carriers and all there.
bool plain(op::sirius_physical_operator const& op)
{
  return !op.has_physical_overrides() && op.get_alternate_physical_types().empty() &&
         op.deferred_output().empty();
}

/// What a Sirius aggregate computes per batch: the columns it groups by and its partials.
struct partial_aggregate {
  std::vector<std::uint32_t> keys;
  std::vector<meld_chain::partial> partials;
  /// The partial's types, the keys' first.
  duckdb::vector<sirius::logical_type> types;
};

std::optional<partial_aggregate> partial_of(
  op::sirius_physical_ungrouped_aggregate const& aggregate, std::string& why)
{
  std::vector<ast::aggregate const*> aggregates;
  for (auto const& expression : aggregate.aggregates) {
    if (!expression->holds<ast::aggregate>()) {
      why = "it computes something other than aggregates";
      return std::nullopt;
    }
    aggregates.push_back(&expression->get<ast::aggregate>());
  }
  auto partials = partials_of(aggregates, why);
  if (!partials) { return std::nullopt; }
  return partial_aggregate{{}, std::move(*partials), aggregate.get_local_output_types()};
}

std::optional<partial_aggregate> partial_of(op::sirius_physical_grouped_aggregate const& aggregate,
                                            std::string& why)
{
  using kind = meld_chain::partial::kind;
  if (aggregate.has_grouping_sets()) {
    why = "it computes grouping sets";
    return std::nullopt;
  }
  partial_aggregate partial;
  for (auto key : aggregate.group_idx) {
    partial.keys.push_back(static_cast<std::uint32_t>(key));
  }
  for (std::size_t i = 0; i < aggregate.cudf_aggregates.size(); ++i) {
    auto const column = static_cast<std::uint32_t>(aggregate.cudf_aggregate_idx[i]);
    switch (aggregate.cudf_aggregates[i]) {
      case cudf::aggregation::Kind::COUNT_ALL:
        partial.partials.push_back({kind::count_star});
        break;
      case cudf::aggregation::Kind::COUNT_VALID:
        partial.partials.push_back({kind::count, column});
        break;
      case cudf::aggregation::Kind::SUM: partial.partials.push_back({kind::sum, column}); break;
      case cudf::aggregation::Kind::MIN: partial.partials.push_back({kind::min, column}); break;
      case cudf::aggregation::Kind::MAX: partial.partials.push_back({kind::max, column}); break;
      default: why = "Meld does not support DISTINCT or STDDEV aggregates"; return std::nullopt;
    }
  }
  partial.types = aggregate.local_types;
  return partial;
}

/// The Meld unit computing @p aggregate's per-batch partial from @p scan's batches through
/// @p chain, which runs from the operator above the scan up to the one below the aggregate.
std::unique_ptr<meld_unit> unit_for(partial_aggregate const& aggregate,
                                    std::vector<op::sirius_physical_operator*> const& chain,
                                    op::sirius_physical_operator const& scan,
                                    std::string& why)
{
  for (auto const* step : chain) {
    if (!plain(*step)) {
      why = "an operator below it holds its columns in other carriers";
      return nullptr;
    }
  }
  if (!plain(scan)) {
    why = "its scan holds its columns in other carriers, or defers some";
    return nullptr;
  }

  meld_chain links;
  links.input_types.assign(scan.types.begin(), scan.types.end());
  // The columns a filter keeps, which Meld is told as a projection of them.
  std::vector<std::vector<std::unique_ptr<ast::node>>> kept_columns;
  auto const* input_types = &scan.types;
  for (auto const* step : chain) {
    if (step->type == SiriusPhysicalOperatorType::FILTER) {
      auto const& filter = static_cast<op::sirius_physical_filter const&>(*step);
      links.steps.emplace_back(meld_chain::filter{filter.expression.get()});
      if (auto const* kept = std::get_if<std::vector<cudf::size_type>>(&filter.output_columns)) {
        auto& references = kept_columns.emplace_back();
        meld_chain::projection projection;
        for (auto column : *kept) {
          references.push_back(std::make_unique<ast::node>(
            ast::reference(static_cast<std::uint32_t>(column), (*input_types)[column])));
          projection.expressions.push_back(references.back().get());
        }
        links.steps.emplace_back(std::move(projection));
      }
    } else {
      auto const& projection = static_cast<op::sirius_physical_projection const&>(*step);
      meld_chain::projection projected;
      for (auto const& expression : projection.select_list) {
        projected.expressions.push_back(expression.get());
      }
      links.steps.emplace_back(std::move(projected));
    }
    input_types = &step->types;
  }
  links.keys     = aggregate.keys;
  links.partials = aggregate.partials;

  auto plan = write_meld_plan(links, why);
  if (!plan) { return nullptr; }
  auto unit = meld_unit::check(plan->text, plan->column_names, why);
  if (!unit) { return nullptr; }

  std::vector<cudf::data_type> partial_types;
  for (auto const& type : aggregate.types) {
    auto cudf_type = get_cudf_type(type);
    if (!cudf_type) {
      why = "Sirius has no cuDF type for its partial " + type.to_string();
      return nullptr;
    }
    partial_types.push_back(*cudf_type);
  }
  if (unit->answer_types() != partial_types) {
    why = "Meld answers at other types than Sirius's partials";
    return nullptr;
  }
  return unit;
}

/// The operators the pass put in place of others, by the operator each replaced.
using replacements =
  std::unordered_map<op::sirius_physical_operator const*, op::sirius_physical_operator*>;

/// Hands the aggregate in @p slot and the filters and projections between it and its scan to Meld,
/// where Meld takes them, putting a @p Meld_aggregate in its place, and answers whether it did.
template <typename Meld_aggregate, typename Aggregate>
bool place_aggregate(duckdb::unique_ptr<op::sirius_physical_operator>& slot,
                     char const* what,
                     replacements& replaced)
{
  auto& aggregate = static_cast<Aggregate&>(*slot);
  std::vector<op::sirius_physical_operator*> chain;
  auto* below = aggregate.children.front().get();
  while ((below->type == SiriusPhysicalOperatorType::FILTER ||
          below->type == SiriusPhysicalOperatorType::PROJECTION) &&
         below->children.size() == 1) {
    chain.push_back(below);
    below = below->children.front().get();
  }
  if (below->type != SiriusPhysicalOperatorType::TABLE_SCAN &&
      below->type != SiriusPhysicalOperatorType::GPU_SCAN) {
    return false;
  }
  // Bottom up, the order Meld runs them in.
  std::reverse(chain.begin(), chain.end());

  std::string why;
  std::unique_ptr<meld_unit> unit;
  if (!plain(aggregate)) {
    why = "it holds its columns in other carriers";
  } else if (auto partial = partial_of(aggregate, why)) {
    unit = unit_for(*partial, chain, *below, why);
  }
  if (!unit) {
    SIRIUS_LOG_DEBUG("[meld] {} stays with Sirius: {}", what, why);
    return false;
  }
  SIRIUS_LOG_INFO("[meld] {} and the {} operator(s) below it run in Meld", what, chain.size());
  if (!chain.empty()) {
    auto scan                  = std::move(chain.front()->children.front());
    aggregate.children.front() = std::move(scan);
  }
  auto const* original = slot.get();
  slot                 = duckdb::make_uniq<Meld_aggregate>(std::move(aggregate), std::move(unit));
  replaced[original]   = slot.get();
  return true;
}

void place(op::sirius_physical_operator& op, std::size_t& placed, replacements& replaced)
{
  if (op.type == SiriusPhysicalOperatorType::RESULT_COLLECTOR) {
    place(static_cast<op::sirius_physical_result_collector&>(op).plan, placed, replaced);
  }
  for (auto& child : op.children) {
    place(*child, placed, replaced);
    if (child->children.size() != 1) { continue; }
    if (child->type == SiriusPhysicalOperatorType::UNGROUPED_AGGREGATE) {
      placed += place_aggregate<meld_ungrouped_aggregate, op::sirius_physical_ungrouped_aggregate>(
        child, "an ungrouped aggregate", replaced);
    } else if (child->type == SiriusPhysicalOperatorType::HASH_GROUP_BY) {
      placed += place_aggregate<meld_grouped_aggregate, op::sirius_physical_grouped_aggregate>(
        child, "a grouped aggregate", replaced);
    }
  }
}

/// Points each merge whose aggregate the pass replaced at what replaced it.
void repoint(op::sirius_physical_operator& op, replacements const& replaced)
{
  if (op.type == SiriusPhysicalOperatorType::RESULT_COLLECTOR) {
    repoint(static_cast<op::sirius_physical_result_collector&>(op).plan, replaced);
  }
  op::sirius_physical_operator** child_op = nullptr;
  if (op.type == SiriusPhysicalOperatorType::MERGE_AGGREGATE) {
    child_op = &static_cast<op::sirius_physical_ungrouped_aggregate_merge&>(op).child_op;
  } else if (op.type == SiriusPhysicalOperatorType::MERGE_GROUP_BY) {
    child_op = &static_cast<op::sirius_physical_grouped_aggregate_merge&>(op).child_op;
  }
  if (child_op) {
    if (auto found = replaced.find(*child_op); found != replaced.end()) {
      *child_op = found->second;
    }
  }
  for (auto& child : op.children) {
    repoint(*child, replaced);
  }
}

}  // namespace

void add_meld_units_option(duckdb::DBConfig& config)
{
  config.AddExtensionOption(
    "meld_units",
    "Hand an aggregate, grouped or not, and the filters and projections between it and its scan "
    "to Meld, which runs them as one unit over each batch on the GPU, where Meld takes them. Off "
    "by default",
    duckdb::LogicalType::BOOLEAN,
    duckdb::Value::BOOLEAN(false));
}

std::size_t place_meld_units(op::sirius_physical_operator& plan)
{
  std::size_t placed = 0;
  replacements replaced;
  place(plan, placed, replaced);
  repoint(plan, replaced);
  return placed;
}

}  // namespace sirius::meld
