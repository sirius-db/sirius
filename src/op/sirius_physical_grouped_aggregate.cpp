/*
 * Copyright 2025, Sirius Contributors.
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

#include "op/sirius_physical_grouped_aggregate.hpp"

#include "cudf/cudf_utils.hpp"
#include "data/data_batch_utils.hpp"
#include "duckdb/common/assert.hpp"
#include "expression_evaluator/expression_evaluator.hpp"
#include "log/logging.hpp"
#include "op/aggregate/aggregate_op_util.hpp"
#include "op/aggregate/gpu_aggregate_impl.hpp"
#include "op/aggregate/wide_integer_sum.hpp"
#include "sirius_config.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/binaryop.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/search.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/unary.hpp>

#include <algorithm>
#include <variant>

namespace sirius {
namespace op {

sirius_physical_grouped_aggregate::sirius_physical_grouped_aggregate(
  duckdb::vector<sirius::logical_type> types,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> expressions,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> groups_p,
  std::size_t estimated_cardinality)
  : sirius_physical_grouped_aggregate(
      std::move(types), std::move(expressions), std::move(groups_p), {}, {}, estimated_cardinality)
{
}

// The parameters for `SELECT a, b, sum(v), GROUPING(a) ... GROUP BY ROLLUP(a, b)`:
// - expressions: the aggregates, each over bound_ref expressions to its input columns.
//   Here `sum(v)`
// - groups_p: the group by keys, each a bound_ref expression. Here `a` and `b`
// - grouping_sets_p: the grouping sets, each a set of positions in groups_p.
//   Here `{0, 1}`, `{0}` and `{}`. A plain GROUP BY has one set with all keys
// - grouping_functions_p: the GROUPING() functions, each the list of its arguments as
//   positions in groups_p. Here `[0]`. Empty when the query has no GROUPING()
sirius_physical_grouped_aggregate::sirius_physical_grouped_aggregate(
  duckdb::vector<sirius::logical_type> types,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> expressions,
  duckdb::vector<std::unique_ptr<sirius::ast::node>> groups_p,
  duckdb::vector<duckdb::GroupingSet> grouping_sets_p,
  duckdb::vector<duckdb::unsafe_vector<duckdb::ProjectionIndex>> grouping_functions_p,
  std::size_t estimated_cardinality,
  std::vector<std::optional<std::uint64_t>> aggregate_input_max_abs)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::HASH_GROUP_BY, std::move(types), estimated_cardinality),
    grouping_sets(std::move(grouping_sets_p))
{
  for (auto const& set : grouping_sets) {
    grouping_set_keys.emplace_back(set.begin(), set.end());
  }
  for (auto const& function : grouping_functions_p) {
    grouping_functions.emplace_back(function.begin(), function.end());
  }
  auto cudf_defs                    = convert_duckdb_aggregates_to_cudf(groups_p, expressions);
  group_idx                         = std::move(cudf_defs.group_idx);
  cudf_aggregates                   = std::move(cudf_defs.cudf_aggregates);
  cudf_aggregate_idx                = std::move(cudf_defs.cudf_aggregate_idx);
  cudf_aggregate_struct_col_indices = std::move(cudf_defs.cudf_aggregate_struct_col_indices);
  aggregate_slots                   = std::move(cudf_defs.aggregate_slots);
  local_types                       = std::move(cudf_defs.local_types);
  has_avg                           = cudf_defs.has_avg;
  has_count_distinct                = cudf_defs.has_count_distinct;
  // `create_plan(LogicalAggregate&)` refuses FIRST over several grouping sets or beside GROUPING().
  D_ASSERT(!(has_first() && has_grouping_sets()));
  // Grouping-set expansion inserts the set id and GROUPING() values before the partial
  // aggregate carriers. Keep their types from the planner's final schema; AVG may expand
  // the aggregate suffix, and STDDEV_SAMP / COUNT(DISTINCT) replace its scalar carriers.
  if (has_grouping_sets()) {
    auto const keys_end   = static_cast<std::ptrdiff_t>(group_idx.size());
    auto const groups_end = static_cast<std::ptrdiff_t>(num_output_group_columns());
    local_types.insert(local_types.begin() + keys_end,
                       this->types.begin() + keys_end,
                       this->types.begin() + groups_end);
  }
  // A bound belongs to the aggregate's SUM slot; AVG's COUNT_VALID slot (sum_idx + 1) needs none.
  cudf_aggregate_input_max_abs.assign(cudf_aggregates.size(), std::nullopt);
  auto const bounded_idx = [](aggregate_slot const& slot) -> std::optional<std::size_t> {
    if (auto const* plain = std::get_if<plain_slot>(&slot)) { return plain->partial_idx; }
    if (auto const* avg = std::get_if<avg_slot>(&slot)) { return avg->sum_idx; }
    if (auto const* stddev = std::get_if<stddev_samp_slot>(&slot)) { return stddev->partial_idx; }
    return std::nullopt;
  };
  for (size_t i = 0; i < aggregate_slots.size() && i < aggregate_input_max_abs.size(); ++i) {
    auto const idx = bounded_idx(aggregate_slots[i]);
    if (aggregate_input_max_abs[i] && idx) {
      cudf_aggregate_input_max_abs[*idx] = aggregate_input_max_abs[i];
    }
  }
  cudf_aggregate_is_wide_integer_sum =
    wide_integer_sum_mask(aggregate_slots, cudf_aggregates.size());
}

duckdb::vector<sirius::logical_type>
sirius_physical_grouped_aggregate::get_count_distinct_local_output_types() const
{
  auto const aggregate_offset = num_output_group_columns();
  if (!has_count_distinct || has_avg || has_first() ||
      types.size() != aggregate_offset + aggregate_slots.size()) {
    throw std::runtime_error(
      "COUNT(DISTINCT) local schema requires a non-AVG, non-FIRST one-slot-per-aggregate layout");
  }

  auto local_types = types;
  for (size_t slot_idx = 0; slot_idx < aggregate_slots.size(); ++slot_idx) {
    if (std::holds_alternative<count_distinct_slot>(aggregate_slots[slot_idx])) {
      local_types[aggregate_offset + slot_idx] = sirius::logical_type::make(sirius::type_id::LIST);
    }
  }
  return local_types;
}

bool sirius_physical_grouped_aggregate::has_stddev_samp() const
{
  return has_slot<stddev_samp_slot>(aggregate_slots);
}

std::set<std::size_t> sirius_physical_grouped_aggregate::value_read_inputs() const
{
  std::set<std::size_t> inputs;
  auto const read = [&](int idx) {
    if (idx >= 0) { inputs.insert(static_cast<std::size_t>(idx)); }
  };
  for (std::size_t i = 0; i < cudf_aggregates.size(); ++i) {
    if (cudf_aggregates[i] == cudf::aggregation::Kind::COUNT_ALL ||
        cudf_aggregates[i] == cudf::aggregation::Kind::COUNT_VALID) {
      continue;
    }
    if (i < cudf_aggregate_idx.size()) { read(cudf_aggregate_idx[i]); }
    if (i < cudf_aggregate_struct_col_indices.size()) {
      for (auto const idx : cudf_aggregate_struct_col_indices[i]) {
        read(idx);
      }
    }
  }
  for (auto const idx : make_carried_block_layout(aggregate_slots).inputs) {
    read(idx);
  }
  return inputs;
}

std::vector<std::optional<cudf::data_type>>
sirius_physical_grouped_aggregate::wide_integer_sum_partial_types() const
{
  auto const layout = partial_layout();
  if (types.size() != layout.num_columns()) { return {}; }
  auto const alternate_partial = [](aggregate_slot const& slot) -> std::optional<std::size_t> {
    if (auto const* plain = std::get_if<plain_slot>(&slot);
        plain && (plain->is_wide_integer_sum || plain->returns_hugeint)) {
      return plain->partial_idx;
    }
    if (auto const* avg = std::get_if<avg_slot>(&slot); avg && avg->is_wide_integer_sum) {
      return avg->sum_idx;
    }
    return std::nullopt;
  };
  std::vector<std::optional<cudf::data_type>> alternates(types.size());
  bool has_alternate = false;
  for (auto const& slot : aggregate_slots) {
    auto const partial = alternate_partial(slot);
    if (!partial) { continue; }
    auto const column  = layout.partial_column(*partial);
    alternates[column] = sirius::require_cudf_type(types[column]) == wide_integer_sum_type()
                           ? cudf::data_type{cudf::type_id::INT64}
                           : wide_integer_sum_type();
    has_alternate      = true;
  }
  if (!has_alternate) { return {}; }
  return alternates;
}

std::unique_ptr<operator_data> sirius_physical_grouped_aggregate::execute(
  const operator_data& input_data, ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_grouped_aggregate::execute"};
  auto& input = dynamic_cast<const pipelineable_operator_data&>(input_data);
  pipelineable_operator_data::readers transient;
  auto const input_batches = input.read_only_batch_view(transient);
  std::vector<std::shared_ptr<::cucascade::data_batch>> results;
  auto const carried = make_carried_block_layout(aggregate_slots);
  for (auto const& input_batch : input_batches) {
    auto* space = input_batch.get_memory_space();
    if (!space) { continue; }
    if (has_grouping_sets()) {
      results.push_back(gpu_aggregate_impl::local_grouping_sets_aggregate(
        input_batch,
        group_idx,
        cudf_aggregates,
        cudf_aggregate_idx,
        cudf_aggregate_struct_col_indices,
        grouping_set_keys,
        grouping_functions,
        stream,
        *space,
        batch_telemetry(),
        cudf_aggregate_input_max_abs,
        cudf_aggregate_is_wide_integer_sum,
        operator_options().enable_low_cardinality_groupby));
      continue;
    }
    auto const last_groups     = _last_batch_groups.load(std::memory_order_relaxed);
    bool const split_wide_sums = last_groups <= split_wide_sum_max_groups;
    cudf::size_type num_groups = 0;
    auto result                = gpu_aggregate_impl::local_grouped_aggregate(
      input_batch,
      group_idx,
      cudf_aggregates,
      cudf_aggregate_idx,
      cudf_aggregate_struct_col_indices,
      carried.inputs,
      carried.order,
      stream,
      *space,
      batch_telemetry(),
      cudf_aggregate_input_max_abs,
      cudf_aggregate_is_wide_integer_sum,
      split_wide_sums,
      &num_groups,
      operator_options().enable_low_cardinality_groupby);
    _last_batch_groups.store(num_groups, std::memory_order_relaxed);
    if (complete_groups && input.whole_row_groups()) {
      result = drop_failed_complete_groups(std::move(result), stream, *space);
    }
    results.push_back(std::move(result));
  }
  return std::make_unique<pipelineable_operator_data>(results);
}

std::shared_ptr<::cucascade::data_batch>
sirius_physical_grouped_aggregate::drop_failed_complete_groups(
  std::shared_ptr<::cucascade::data_batch> partial,
  ::cuda::stream_ref stream,
  ::cucascade::memory::memory_space& space)
{
  auto const& filter = *complete_groups;
  auto const ro      = partial->to_read_only();
  auto const view    = get_cudf_table_view(ro);
  auto const keys    = view.column(filter.key);
  if (keys.type() != filter.row_group_bounds->type() || view.num_rows() == 0) { return partial; }
  for (cudf::size_type i = 0; i < view.num_columns(); ++i) {
    // The predicate was bound to the merge's output, which has the declared types.
    if (view.column(i).type() != require_cudf_type(types[i])) { return partial; }
  }
  auto const mr = space.get_default_allocator();
  // A group whose key is a row-group bound may continue in another row group.
  auto open = cudf::contains(filter.row_group_bounds->view(), keys, stream, mr);
  if (keys.has_nulls()) {
    // A NULL key's group gathers the NULLs of every row group.
    auto const null_key = cudf::is_null(keys, stream, mr);
    open                = cudf::binary_operation(open->view(),
                                  null_key->view(),
                                  cudf::binary_operator::NULL_LOGICAL_OR,
                                  cudf::data_type{cudf::type_id::BOOL8},
                                  stream,
                                  mr);
  }
  // The predicate sees only whole groups: on a part of a group it can raise an error, such as a
  // cast out of range, that the group's final value would not.
  auto const whole_mask =
    cudf::unary_operation(open->view(), cudf::unary_operator::NOT, stream, mr);
  auto const whole = sirius::apply_retention_mask(view, whole_mask->view(), stream, mr);
  auto kept        = std::unique_ptr<cudf::table>{};
  if (whole->num_rows() > 0) {
    sirius::expression_evaluator evaluator(*filter.predicate,
                                           mr,
                                           stream,
                                           expression_policy(),
                                           expression_evaluator::default_min_ast_size,
                                           like_swar_fastpath_enabled(),
                                           expression_caches());
    // As in sirius_physical_filter: an AND or OR evaluates each operand only on the rows still
    // undecided, so a guard such as MAX(v) <> 0 protects the operand after it.
    evaluator.enable_short_circuit();
    auto const passed = evaluator.select(whole->view());
    auto const parts  = sirius::apply_retention_mask(view, open->view(), stream, mr);
    kept =
      cudf::concatenate(std::vector<cudf::table_view>{parts->view(), passed->view()}, stream, mr);
  }
  auto const kept_rows = kept ? kept->num_rows() : view.num_rows();
  filter.groups_seen.fetch_add(static_cast<std::uint64_t>(view.num_rows()),
                               std::memory_order_relaxed);
  filter.groups_kept.fetch_add(static_cast<std::uint64_t>(kept_rows), std::memory_order_relaxed);
  if (kept_rows == view.num_rows()) { return partial; }
  return make_data_batch(std::move(kept), space, stream, batch_telemetry());
}

complete_group_having::~complete_group_having()
{
  auto const seen = groups_seen.load(std::memory_order_relaxed);
  if (seen != 0) {
    // A destructor must not throw, and formatting the message may fail to allocate.
    sirius::log::log_noexcept([&] {
      SIRIUS_LOG_INFO("[complete-group HAVING] kept {} of {} partial groups",
                      groups_kept.load(std::memory_order_relaxed),
                      seen);
    });
  }
}
}  // namespace op
}  // namespace sirius
