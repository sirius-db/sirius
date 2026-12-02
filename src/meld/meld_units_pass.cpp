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
#include "meld/meld_filter.hpp"
#include "meld/meld_grouped_aggregate.hpp"
#include "meld/meld_operator.hpp"
#include "meld/meld_plan_writer.hpp"
#include "meld/meld_projection.hpp"
#include "meld/meld_ungrouped_aggregate.hpp"
#include "meld/meld_unit.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/sirius_physical_filter.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_projection.hpp"
#include "op/sirius_physical_result_collector.hpp"
#include "op/sirius_physical_ungrouped_aggregate.hpp"

#include <algorithm>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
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
  meld_chain::aggregation aggregation;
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
  return partial_aggregate{{{}, std::move(*partials)}, aggregate.get_local_output_types()};
}

std::optional<partial_aggregate> partial_of(op::sirius_physical_grouped_aggregate const& aggregate,
                                            std::string& why)
{
  using kind = meld_chain::partial::kind;
  if (aggregate.has_grouping_sets()) {
    why = "it computes grouping sets";
    return std::nullopt;
  }
  for (auto const& slot : aggregate.aggregate_slots) {
    if (!std::holds_alternative<op::plain_slot>(slot) &&
        !std::holds_alternative<op::avg_slot>(slot)) {
      why = "Meld only supports COUNT, SUM, MIN, MAX and AVG";
      return std::nullopt;
    }
  }
  partial_aggregate partial;
  for (auto key : aggregate.group_idx) {
    partial.aggregation.keys.push_back(static_cast<std::uint32_t>(key));
  }
  for (std::size_t i = 0; i < aggregate.cudf_aggregates.size(); ++i) {
    auto const column = static_cast<std::uint32_t>(aggregate.cudf_aggregate_idx[i]);
    switch (aggregate.cudf_aggregates[i]) {
      case cudf::aggregation::Kind::COUNT_ALL:
        partial.aggregation.partials.push_back({kind::count_star});
        break;
      case cudf::aggregation::Kind::COUNT_VALID:
        partial.aggregation.partials.push_back({kind::count, column});
        break;
      case cudf::aggregation::Kind::SUM:
        partial.aggregation.partials.push_back({kind::sum, column});
        break;
      case cudf::aggregation::Kind::MIN:
        partial.aggregation.partials.push_back({kind::min, column});
        break;
      case cudf::aggregation::Kind::MAX:
        partial.aggregation.partials.push_back({kind::max, column});
        break;
      default: why = "Meld does not support one of its cuDF aggregations"; return std::nullopt;
    }
  }
  partial.types = aggregate.local_types;
  return partial;
}

/// The inner join Meld runs in place of @p join, or nothing, saying why in @p why.
std::optional<meld_chain::inner_join> join_of(op::sirius_physical_hash_join const& join,
                                              std::string& why)
{
  if (join.join_type != duckdb::JoinType::INNER) {
    why = "Meld does not support a " + duckdb::JoinTypeToString(join.join_type) + " join";
    return std::nullopt;
  }
  for (auto const& side : join.children) {
    if (!plain(*side)) {
      why = "a side of it holds its columns in other carriers, or defers some";
      return std::nullopt;
    }
  }
  meld_chain::inner_join pairing;
  auto const& build_types = join.children[1]->types;
  pairing.build_types.assign(build_types.begin(), build_types.end());
  for (auto const& condition : join.conditions) {
    pairing.conditions.push_back(&condition);
  }
  for (auto column : join.lhs_output_columns.col_idxs) {
    pairing.probe_columns.push_back(static_cast<std::uint32_t>(column));
  }
  for (auto column : join.rhs_output_columns.col_idxs) {
    pairing.build_columns.push_back(static_cast<std::uint32_t>(column));
  }
  return pairing;
}

/// The Meld unit running @p chain, bottom up from the operator above @p source, over each of the
/// source's batches, and then @p aggregate if there is one. It answers at @p answer_types. A unit
/// for @p join, which @p source then is, runs the chain over the pairs it yields.
std::unique_ptr<meld_unit> unit_for(std::optional<meld_chain::aggregation> aggregate,
                                    duckdb::vector<sirius::logical_type> const& answer_types,
                                    std::vector<op::sirius_physical_operator*> const& chain,
                                    op::sirius_physical_operator const& source,
                                    std::string& why,
                                    op::sirius_physical_hash_join const* join = nullptr)
{
  meld_chain links;
  if (join) {
    auto pairing = join_of(*join, why);
    if (!pairing) { return nullptr; }
    links.join         = std::move(*pairing);
    auto const& probed = join->children[0]->types;
    links.input_types.assign(probed.begin(), probed.end());
  } else {
    links.input_types.assign(source.types.begin(), source.types.end());
  }
  // The columns a filter keeps, which Meld is told as a projection of them.
  std::vector<std::vector<std::unique_ptr<ast::node>>> kept_columns;
  auto const* input_types = &source.types;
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
  links.aggregate = std::move(aggregate);

  auto plan = write_meld_plan(links, why);
  if (!plan) { return nullptr; }
  // After the plan is written, so that what Meld does not support is the reason given.
  for (auto const* step : chain) {
    if (!plain(*step)) {
      why = "an operator below it holds its columns in other carriers";
      return nullptr;
    }
  }
  if (!plain(source)) {
    why = "what it reads holds its columns in other carriers, or defers some";
    return nullptr;
  }
  auto unit = meld_unit::check(plan->text, plan->column_names, plan->build_column_names, why);
  if (!unit) { return nullptr; }

  std::vector<cudf::data_type> wanted_types;
  for (auto const& type : answer_types) {
    auto cudf_type = get_cudf_type(type);
    if (!cudf_type) {
      why = "Sirius has no cuDF type for its column " + type.to_string();
      return nullptr;
    }
    wanted_types.push_back(*cudf_type);
  }
  if (unit->answer_types() != wanted_types) {
    why = "Meld answers at other types than Sirius's";
    return nullptr;
  }
  return unit;
}

/// What the pass learned while placing units: the operators it took out of the plan for Meld, why
/// it left others with Sirius, and the projections it left passing on the columns of a Meld
/// projection below them.
struct pass_state {
  std::vector<placement> absorbed;
  std::unordered_map<op::sirius_physical_operator const*, std::string> refused;
  std::unordered_set<op::sirius_physical_operator const*> passing_on;
};

bool is_filter_or_projection(op::sirius_physical_operator const& op)
{
  return (op.type == SiriusPhysicalOperatorType::FILTER ||
          op.type == SiriusPhysicalOperatorType::PROJECTION) &&
         op.children.size() == 1;
}

bool is_scan(op::sirius_physical_operator const& op)
{
  return op.type == SiriusPhysicalOperatorType::TABLE_SCAN ||
         op.type == SiriusPhysicalOperatorType::GPU_SCAN;
}

/// Filters and projections over what a unit reads, bottom up, the order Meld runs them in.
struct chain {
  std::vector<op::sirius_physical_operator*> steps;
  /// What the unit reads the batches of: a table scan, the dynamic filter a join applies to one,
  /// a hash join, or, for a unit answering rows, the merge of an aggregate's partials.
  op::sirius_physical_operator* source = nullptr;
};

bool is_hash_join(op::sirius_physical_operator const& op)
{
  return op.type == SiriusPhysicalOperatorType::HASH_JOIN && op.children.size() == 2;
}

bool is_merge(op::sirius_physical_operator const& op)
{
  return op.type == SiriusPhysicalOperatorType::MERGE_GROUP_BY ||
         op.type == SiriusPhysicalOperatorType::MERGE_AGGREGATE;
}

/// The filters and projections from @p top down to what a unit can read below them, or nothing
/// where they end in something else. @p top may be what is read itself.
std::optional<chain> chain_from(op::sirius_physical_operator& top, bool from_merges)
{
  chain found;
  auto* below = &top;
  while (is_filter_or_projection(*below)) {
    found.steps.push_back(below);
    below = below->children.front().get();
  }
  bool const readable =
    is_scan(*below) || is_hash_join(*below) || (from_merges && is_merge(*below)) ||
    (below->type == SiriusPhysicalOperatorType::DYNAMIC_FILTER && below->children.size() == 1 &&
     is_scan(*below->children.front()) && plain(*below->children.front()));
  if (!readable) { return std::nullopt; }
  std::reverse(found.steps.begin(), found.steps.end());
  found.source = below;
  return found;
}

/// The hash join under the filters and projections from @p top down, and those, bottom up, or
/// nothing where they end in something else.
std::optional<chain> join_below(op::sirius_physical_operator& top)
{
  chain found;
  auto* below = &top;
  while (is_filter_or_projection(*below)) {
    found.steps.push_back(below);
    below = below->children.front().get();
  }
  if (!is_hash_join(*below)) { return std::nullopt; }
  std::reverse(found.steps.begin(), found.steps.end());
  found.source = below;
  return found;
}

/// Takes @p absorbed, the operators between @p host and @p source, out of the plan, so that
/// @p host reads the batches of @p source.
void absorb(op::sirius_physical_operator& host,
            std::vector<op::sirius_physical_operator*> const& absorbed,
            op::sirius_physical_operator& source,
            pass_state& state)
{
  for (auto const* step : absorbed) {
    state.absorbed.push_back({step->type, {}});
  }
  if (!absorbed.empty()) {
    auto taken            = std::move(absorbed.front()->children.front());
    host.children.front() = std::move(taken);
  }
  if (source.type == SiriusPhysicalOperatorType::GPU_SCAN) {
    static_cast<op::scan::sirius_gpu_scan_operator&>(source).pass_compressed_batches();
  }
}

/// Puts a @p Meld_operator running @p unit in place of the @p Operator in @p slot.
template <typename Meld_operator, typename Operator>
void replace(duckdb::unique_ptr<op::sirius_physical_operator>& slot,
             std::unique_ptr<meld_unit> unit,
             pass_state& state)
{
  slot =
    duckdb::make_uniq<Meld_operator>(std::move(static_cast<Operator&>(*slot)), std::move(unit));
}

/// Hands the aggregate in @p slot and the filters and projections between it and its scan to Meld,
/// where Meld takes them, putting a @p Meld_aggregate in its place.
template <typename Meld_aggregate, typename Aggregate>
void place_aggregate(duckdb::unique_ptr<op::sirius_physical_operator>& slot,
                     char const* what,
                     pass_state& state)
{
  auto& aggregate = static_cast<Aggregate&>(*slot);
  auto chain      = chain_from(*aggregate.children.front(), /*from_merges=*/false);
  if (!chain) {
    state.refused[&aggregate] = "its input is not filters and projections over a table scan";
    return;
  }
  std::string why;
  std::unique_ptr<meld_unit> unit;
  if (auto partial = partial_of(aggregate, why)) {
    if (!plain(aggregate)) {
      // After partial_of, so that what Meld does not support is the reason given: an integer
      // sum, for one, makes the aggregate's partials come in two carriers.
      why = "it holds its columns in other carriers";
    } else {
      unit = unit_for(
        std::move(partial->aggregation), partial->types, chain->steps, *chain->source, why);
    }
  }
  if (!unit) {
    SIRIUS_LOG_DEBUG("[meld] {} stays with Sirius: {}", what, why);
    state.refused[&aggregate] = why;
    for (auto const* step : chain->steps) {
      state.refused[step] = "the aggregate above it stays with Sirius";
    }
    return;
  }
  SIRIUS_LOG_INFO(
    "[meld] {} and the {} operator(s) below it run in Meld", what, chain->steps.size());
  absorb(aggregate, chain->steps, *chain->source, state);
  replace<Meld_aggregate, Aggregate>(slot, std::move(unit), state);
}

/// The Meld unit answering the rows @p top, a filter or projection, keeps, having taken the
/// filters and projections between it and what it reads out of the plan, or null where Meld does
/// not take them.
std::unique_ptr<meld_unit> rows_unit(op::sirius_physical_operator& top, pass_state& state)
{
  auto chain = chain_from(top, /*from_merges=*/true);
  if (!chain) { return nullptr; }
  std::string why;
  auto unit = unit_for(std::nullopt, top.types, chain->steps, *chain->source, why);
  if (!unit) {
    SIRIUS_LOG_DEBUG("[meld] the rows of a {} stay with Sirius: {}",
                     op::SiriusPhysicalOperatorToString(top.type),
                     why);
    state.refused[&top] = why;
    for (auto const* step : chain->steps) {
      if (step != &top) { state.refused[step] = "the operator above it stays with Sirius"; }
    }
    return nullptr;
  }
  SIRIUS_LOG_INFO("[meld] the rows of {} operator(s) are answered in Meld", chain->steps.size());
  std::vector<op::sirius_physical_operator*> absorbed(chain->steps.begin(), chain->steps.end() - 1);
  absorb(top, absorbed, *chain->source, state);
  return unit;
}

/// Hands the filter or projection in @p slot and those between it and what it reads to Meld, where
/// Meld takes them, putting a Meld filter or projection answering its rows in its place.
void place_rows(duckdb::unique_ptr<op::sirius_physical_operator>& slot, pass_state& state)
{
  auto unit = rows_unit(*slot, state);
  if (!unit) { return; }
  if (slot->type == SiriusPhysicalOperatorType::FILTER) {
    replace<meld_filter, op::sirius_physical_filter>(slot, std::move(unit), state);
  } else {
    replace<meld_projection, op::sirius_physical_projection>(slot, std::move(unit), state);
  }
}

/// Hands @p root, the operator the result collector reads, and the filters and projections
/// between it and what it reads to Meld, where Meld takes them. The collector holds @p root itself,
/// so a projection stays, passing on the columns of the Meld projection that takes its place below
/// it.
void place_root_rows(op::sirius_physical_operator& root, pass_state& state)
{
  if (auto joined = join_below(root)) {
    state.refused[joined->source] = "Meld does not support a join whose rows go to the result";
  }
  if (!is_filter_or_projection(root)) { return; }
  if (root.type != SiriusPhysicalOperatorType::PROJECTION) {
    if (chain_from(root, /*from_merges=*/true)) {
      state.refused[&root] = "Meld does not support a filter at the root";
    }
    return;
  }
  auto unit = rows_unit(root, state);
  if (!unit) { return; }
  auto& projection = static_cast<op::sirius_physical_projection&>(root);
  auto const types = projection.types;
  auto meld        = duckdb::make_uniq<meld_projection>(std::move(projection), std::move(unit));
  projection.types = types;
  duckdb::vector<std::unique_ptr<ast::node>> passed_on;
  for (std::size_t column = 0; column < types.size(); ++column) {
    passed_on.push_back(std::make_unique<ast::node>(
      ast::reference(static_cast<std::uint32_t>(column), types[column])));
  }
  projection.select_list = std::move(passed_on);
  projection.children.clear();
  projection.children.push_back(std::move(meld));
  state.passing_on.insert(&projection);
}

/// Hands @p join and @p steps, the filters and projections above it, bottom up, to Meld, where Meld
/// takes them, to answer the rows the last of them keeps. @p slot holds the last of them, and then
/// holds the join. Says whether Meld took them.
bool place_join(op::sirius_physical_hash_join& join,
                std::vector<op::sirius_physical_operator*> const& steps,
                duckdb::unique_ptr<op::sirius_physical_operator>& slot,
                pass_state& state)
{
  std::string why;
  auto unit = unit_for(
    std::nullopt, steps.empty() ? join.types : steps.back()->types, steps, join, why, &join);
  if (!unit) {
    SIRIUS_LOG_DEBUG("[meld] a hash join stays with Sirius: {}", why);
    state.refused[&join] = why;
    return false;
  }
  SIRIUS_LOG_INFO("[meld] a hash join and the {} operator(s) above it run in Meld", steps.size());
  join.meld = std::move(unit);
  // BUILD_PROBE would build cuDF's hash table and keep it for the probes, which Meld does not read.
  join.max_build_probe_resident_bytes = 0;
  if (!steps.empty()) {
    for (auto const* step : steps) {
      state.absorbed.push_back({step->type, {}});
    }
    join.types = steps.back()->types;
    auto taken = std::move(steps.front()->children.front());
    slot       = std::move(taken);
  }
  return true;
}

bool is_aggregate(SiriusPhysicalOperatorType type)
{
  return type == SiriusPhysicalOperatorType::UNGROUPED_AGGREGATE ||
         type == SiriusPhysicalOperatorType::HASH_GROUP_BY;
}

/// Whether a unit answering rows is placed in front of @p consumer.
bool takes_rows(SiriusPhysicalOperatorType consumer)
{
  switch (consumer) {
    case SiriusPhysicalOperatorType::PARTITION:
    case SiriusPhysicalOperatorType::CONCAT:
    case SiriusPhysicalOperatorType::ORDER_BY:
    case SiriusPhysicalOperatorType::TOP_N: return true;
    default: return false;
  }
}

/// Places a unit answering rows in @p slot, an input of @p consumer, or says why not.
void place_input(op::sirius_physical_operator const& consumer,
                 duckdb::unique_ptr<op::sirius_physical_operator>& slot,
                 pass_state& state)
{
  if (!is_filter_or_projection(consumer)) {
    if (auto joined = join_below(*slot);
        joined && place_join(static_cast<op::sirius_physical_hash_join&>(*joined->source),
                             joined->steps,
                             slot,
                             state)) {
      return;
    }
  }
  if (!is_filter_or_projection(*slot)) { return; }
  if (takes_rows(consumer.type)) {
    place_rows(slot, state);
  } else if (!is_filter_or_projection(consumer) && !is_aggregate(consumer.type) &&
             chain_from(*slot, /*from_merges=*/true)) {
    state.refused[slot.get()] =
      "Meld does not support feeding a " + op::SiriusPhysicalOperatorToString(consumer.type);
  }
}

void place(op::sirius_physical_operator& op, pass_state& state)
{
  if (op.type == SiriusPhysicalOperatorType::RESULT_COLLECTOR) {
    auto& plan = static_cast<op::sirius_physical_result_collector&>(op).plan;
    place(plan, state);
    place_root_rows(plan, state);
  }
  for (auto& child : op.children) {
    place(*child.get(), state);
    if (child->children.size() == 1) {
      if (child->type == SiriusPhysicalOperatorType::UNGROUPED_AGGREGATE) {
        place_aggregate<meld_ungrouped_aggregate, op::sirius_physical_ungrouped_aggregate>(
          child, "an ungrouped aggregate", state);
      } else if (child->type == SiriusPhysicalOperatorType::HASH_GROUP_BY) {
        place_aggregate<meld_grouped_aggregate, op::sirius_physical_grouped_aggregate>(
          child, "a grouped aggregate", state);
      }
    }
    place_input(op, child, state);
  }
}

bool is_meld_kind(SiriusPhysicalOperatorType type)
{
  switch (type) {
    case SiriusPhysicalOperatorType::FILTER:
    case SiriusPhysicalOperatorType::PROJECTION:
    case SiriusPhysicalOperatorType::HASH_JOIN:
    case SiriusPhysicalOperatorType::NESTED_LOOP_JOIN:
    case SiriusPhysicalOperatorType::CROSS_PRODUCT:
    case SiriusPhysicalOperatorType::DENSE_COUNT_JOIN:
    case SiriusPhysicalOperatorType::UNGROUPED_AGGREGATE:
    case SiriusPhysicalOperatorType::HASH_GROUP_BY:
    case SiriusPhysicalOperatorType::PERFECT_HASH_GROUP_BY: return true;
    default: return false;
  }
}

bool runs_in_meld(op::sirius_physical_operator const& op)
{
  if (op.type == SiriusPhysicalOperatorType::HASH_JOIN) {
    return static_cast<op::sirius_physical_hash_join const&>(op).meld != nullptr;
  }
  return dynamic_cast<meld_operator const*>(&op) != nullptr;
}

/// Adds what became of @p op and of the operators below it to @p placements.
void survey(op::sirius_physical_operator const& op,
            pass_state const& state,
            std::vector<placement>& placements)
{
  if (is_meld_kind(op.type) && !state.passing_on.contains(&op)) {
    std::string why;
    if (!runs_in_meld(op)) {
      auto found = state.refused.find(&op);
      why        = found != state.refused.end() ? found->second : "Meld is not offered it";
      // Meld's notes below the first line name its IR, which the debug log has.
      why = why.substr(0, why.find('\n'));
    }
    placements.push_back({op.type, std::move(why)});
  }
  if (op.type == SiriusPhysicalOperatorType::RESULT_COLLECTOR) {
    survey(static_cast<op::sirius_physical_result_collector const&>(op).plan, state, placements);
  }
  for (auto const& child : op.children) {
    survey(*child, state, placements);
  }
}

std::mutex latest_mutex;
std::vector<placement> latest;

}  // namespace

void add_meld_units_option(duckdb::DBConfig& config)
{
  config.AddExtensionOption(
    "meld_units",
    "Hand an aggregate, grouped or not, or the rows a partition, sort or the result reads, and the "
    "filters and projections between it and its scan to Meld, which runs them as one unit over "
    "each batch on the GPU, where Meld takes them. Off by default",
    duckdb::LogicalType::BOOLEAN,
    duckdb::Value::BOOLEAN(false));
}

std::vector<placement> place_meld_units(op::sirius_physical_operator& plan)
{
  pass_state state;
  place(plan, state);
  auto placements = std::move(state.absorbed);
  survey(plan, state, placements);
  std::lock_guard lock(latest_mutex);
  latest = placements;
  return placements;
}

std::vector<placement> latest_placements()
{
  std::lock_guard lock(latest_mutex);
  return latest;
}

}  // namespace sirius::meld
