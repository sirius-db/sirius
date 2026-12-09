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

#include "op/sirius_physical_window.hpp"

#include "cudf/cudf_utils.hpp"
#include "data/data_batch_utils.hpp"
#include "op/key_preparation.hpp"
#include "pipeline/sirius_pipeline.hpp"  // IWYU pragma: keep
#include "telemetry/nvtx.hpp"

#include <cudf/utilities/traits.hpp>

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <type_traits>

namespace sirius::op {

// A window of aggregates over the whole partition.
sirius_physical_window::sirius_physical_window(duckdb::vector<logical_type> output_types,
                                               duckdb::vector<logical_type> prepared_types,
                                               std::size_t input_width,
                                               whole_partition_plan plan,
                                               std::size_t estimated_cardinality)
  : sirius_physical_operator(TYPE, std::move(output_types), estimated_cardinality),
    _prepared_types(std::move(prepared_types)),
    _input_width(input_width),
    _partition_columns(plan.group_columns),
    _mode(std::move(plan))
{
  auto const& aggregate_plan = std::get<whole_partition_plan>(_mode);
  auto const valid_slot      = [&](cudf::size_type slot) {
    return slot >= 0 && static_cast<std::size_t>(slot) < _prepared_types.size();
  };
  if (aggregate_plan.outputs.empty() ||
      !std::all_of(_partition_columns.begin(), _partition_columns.end(), valid_slot) ||
      !std::all_of(aggregate_plan.argument_columns.begin(),
                   aggregate_plan.argument_columns.end(),
                   valid_slot)) {
    throw std::invalid_argument("Window key or argument is outside its prepared schema");
  }
  if (_input_width > _prepared_types.size() ||
      types.size() != _input_width + aggregate_plan.outputs.size()) {
    throw std::invalid_argument("Window output schema does not match its prepared input");
  }
}

// A window of ranking functions over the window ORDER BY.
sirius_physical_window::sirius_physical_window(duckdb::vector<logical_type> output_types,
                                               duckdb::vector<logical_type> prepared_types,
                                               std::size_t input_width,
                                               std::vector<cudf::size_type> partition_columns,
                                               window_order order,
                                               std::vector<ranking_function> ranking_functions,
                                               std::size_t estimated_cardinality)
  : sirius_physical_operator(TYPE, std::move(output_types), estimated_cardinality),
    _prepared_types(std::move(prepared_types)),
    _input_width(input_width),
    _partition_columns(std::move(partition_columns)),
    _mode(ranking_mode{std::move(order), std::move(ranking_functions)})
{
  auto const& ranking   = std::get<ranking_mode>(_mode);
  auto const valid_slot = [&](cudf::size_type slot) {
    return slot >= 0 && static_cast<std::size_t>(slot) < _prepared_types.size();
  };
  if (ranking.functions.empty() || ranking.order.columns.empty() ||
      ranking.order.directions.size() != ranking.order.columns.size() ||
      ranking.order.nulls.size() != ranking.order.columns.size() ||
      !std::all_of(_partition_columns.begin(), _partition_columns.end(), valid_slot) ||
      !std::all_of(ranking.order.columns.begin(), ranking.order.columns.end(), valid_slot)) {
    throw std::invalid_argument("Window key or order key is outside its prepared schema");
  }
  if (_input_width > _prepared_types.size() ||
      types.size() != _input_width + ranking.functions.size()) {
    throw std::invalid_argument("Window output schema does not match its prepared input");
  }
}

// A window of running aggregates over the window ORDER BY.
sirius_physical_window::sirius_physical_window(duckdb::vector<logical_type> output_types,
                                               duckdb::vector<logical_type> prepared_types,
                                               std::size_t input_width,
                                               std::vector<cudf::size_type> partition_columns,
                                               window_order order,
                                               std::vector<window_aggregate> aggregates,
                                               std::size_t estimated_cardinality)
  : sirius_physical_operator(TYPE, std::move(output_types), estimated_cardinality),
    _prepared_types(std::move(prepared_types)),
    _input_width(input_width),
    _partition_columns(std::move(partition_columns)),
    _mode(cumulative_mode{std::move(order), std::move(aggregates)})
{
  auto const& cumulative = std::get<cumulative_mode>(_mode);
  auto const valid_slot  = [&](cudf::size_type slot) {
    return slot >= 0 && static_cast<std::size_t>(slot) < _prepared_types.size();
  };
  if (cumulative.aggregates.empty() || cumulative.order.columns.empty() ||
      cumulative.order.directions.size() != cumulative.order.columns.size() ||
      cumulative.order.nulls.size() != cumulative.order.columns.size() ||
      !std::all_of(_partition_columns.begin(), _partition_columns.end(), valid_slot) ||
      !std::all_of(cumulative.order.columns.begin(), cumulative.order.columns.end(), valid_slot) ||
      !std::all_of(cumulative.aggregates.begin(),
                   cumulative.aggregates.end(),
                   [&](auto const& aggregate) { return valid_slot(aggregate.argument_column); })) {
    throw std::invalid_argument("Window key, order key or argument is outside its prepared schema");
  }
  if (_input_width > _prepared_types.size() ||
      types.size() != _input_width + cumulative.aggregates.size()) {
    throw std::invalid_argument("Window output schema does not match its prepared input");
  }
}

// A window of framed aggregates over input sorted on the partition and order keys.
sirius_physical_window::sirius_physical_window(duckdb::vector<logical_type> output_types,
                                               duckdb::vector<logical_type> prepared_types,
                                               std::size_t input_width,
                                               framed_window_plan plan,
                                               std::size_t estimated_cardinality,
                                               framed_cut_mode cut_mode)
  : sirius_physical_operator(TYPE, std::move(output_types), estimated_cardinality),
    _prepared_types(std::move(prepared_types)),
    _input_width(input_width),
    _partition_columns(plan.group_columns),
    _mode(framed_mode{
      std::move(plan),
      cut_mode,
      cut_mode == framed_cut_mode::full_key ? std::make_shared<window_range_index>() : nullptr,
      std::nullopt,
      false})
{
  auto const& framed    = std::get<framed_mode>(_mode).plan;
  auto const valid_slot = [&](cudf::size_type slot) {
    return slot >= 0 && static_cast<std::size_t>(slot) < _prepared_types.size();
  };
  bool const missing_cut_keys = cut_mode == framed_cut_mode::partition_keys
                                  ? _partition_columns.empty()
                                  : (_partition_columns.empty() && framed.order.columns.empty());
  if (framed.outputs.empty() || missing_cut_keys ||
      framed.order.directions.size() != framed.order.columns.size() ||
      framed.order.nulls.size() != framed.order.columns.size() ||
      !std::all_of(_partition_columns.begin(), _partition_columns.end(), valid_slot) ||
      !std::all_of(framed.order.columns.begin(), framed.order.columns.end(), valid_slot) ||
      !std::all_of(framed.argument_columns.begin(), framed.argument_columns.end(), valid_slot)) {
    throw std::invalid_argument("Window key, order key or argument is outside its prepared schema");
  }
  if (_input_width > _prepared_types.size() ||
      types.size() != _input_width + framed.outputs.size()) {
    throw std::invalid_argument("Window output schema does not match its prepared input");
  }
}

window_exchange sirius_physical_window::input_exchange() const
{
  if (auto const* framed = std::get_if<framed_mode>(&_mode)) {
    return framed->cut_mode == framed_cut_mode::full_key ? window_exchange::sorted_full_key
                                                         : window_exchange::sorted;
  }
  return window_exchange::hash;
}

window_order const& sirius_physical_window::order() const
{
  static window_order const unordered{};
  if (auto const* ranking = std::get_if<ranking_mode>(&_mode)) { return ranking->order; }
  if (auto const* cumulative = std::get_if<cumulative_mode>(&_mode)) { return cumulative->order; }
  if (auto const* framed = std::get_if<framed_mode>(&_mode)) { return framed->plan.order; }
  return unordered;
}

std::shared_ptr<window_range_index> sirius_physical_window::range_index() const
{
  if (auto const* framed = std::get_if<framed_mode>(&_mode)) { return framed->range_index; }
  return nullptr;
}

std::vector<std::optional<cudf::data_type>> sirius_physical_window::restore_key_types() const
{
  auto const* framed = std::get_if<framed_mode>(&_mode);
  if (!framed) { return {}; }
  auto const logical_cols  = logical_type_columns(framed->plan);
  auto const needs_logical = [&](cudf::size_type slot) -> std::optional<cudf::data_type> {
    if (std::find(logical_cols.begin(), logical_cols.end(), slot) == logical_cols.end()) {
      return std::nullopt;
    }
    return require_cudf_type(_prepared_types[static_cast<std::size_t>(slot)]);
  };
  std::vector<std::optional<cudf::data_type>> out;
  out.reserve(_partition_columns.size() + framed->plan.order.columns.size());
  for (auto const slot : _partition_columns) {
    out.push_back(needs_logical(slot));
  }
  for (auto const slot : framed->plan.order.columns) {
    out.push_back(needs_logical(slot));
  }
  return out;
}

MemoryBarrierType sirius_physical_window::input_barrier_for(
  sirius_physical_operator const& producer) const
{
  // Each merged range holds complete partitions and depends on no other range.
  if (input_exchange() == window_exchange::sorted &&
      producer.type == SiriusPhysicalOperatorType::MERGE_SORT) {
    return MemoryBarrierType::PIPELINE;
  }
  return sirius_physical_operator::input_barrier_for(producer);
}

// The next complete bucket from CONCAT or merged range from MERGE_SORT, or nullptr when none is
// ready. A task takes one batch, so each batch must hold every row of the partitions it contains.
// CONCAT assembles one batch per bucket, and MERGE_SORT publishes one batch per range.
std::unique_ptr<operator_data> sirius_physical_window::get_next_task_input_data()
{
  std::lock_guard<std::mutex> guard(lock);
  auto const* port = get_port("default");
  if (port->type == MemoryBarrierType::FULL && port->src_pipeline &&
      !port->src_pipeline->is_pipeline_finished()) {
    return nullptr;
  }
  if (auto* framed = std::get_if<framed_mode>(&_mode);
      framed && framed->cut_mode == framed_cut_mode::full_key) {
    if (!framed->claims) {
      framed->range_index->finalize();
      framed->claims.emplace(
        framed->range_index->descriptors(), framed->plan, framed->allow_detached_rows);
    }
    auto claimed = framed->claims->claim_next(*port->repo);
    if (!claimed) { return nullptr; }
    return std::make_unique<window_cursor_task_data>(
      claimed->primary_index, std::move(claimed->primary_batch), std::move(claimed->neighbours));
  }
  // CONCAT preserves bucket indices in its ordinary publication. The base acquisition only
  // pops repository partition 0. Drain all buckets here, including gaps, one assembled batch
  // per task. Completion and task accounting still belong to the ordinary pipeline lifecycle.
  for (std::size_t partition = 0; partition < port->repo->num_partitions(); ++partition) {
    if (auto batch = port->repo->pop_next_data_batch(partition)) {
      return std::make_unique<pipelineable_operator_data>(
        std::vector<std::shared_ptr<cucascade::data_batch>>{std::move(batch)});
    }
  }
  return nullptr;
}

std::size_t sirius_physical_window::workspace_bytes(std::size_t rows, std::size_t input_bytes) const
{
  // Cold-start estimate, not a skew guarantee. Allow copied group keys (including strings),
  // groupby and distinct-join hash tables, the row-to-group map, restored/widened arguments,
  // checked SUM structs, counts/AVG temporaries, and expanded output columns. Worst case: one
  // group per row. History refines this after execution, and native OOM follows ordinary retries.
  // A ranking window needs about 24 bytes per row for each function: the INT32 scan result, the
  // scattered result and the INT64 cast. The sort order is shared by all functions.
  // A framed window reads sorted input, so it needs no hash table or sort: a cast argument and a
  // result per aggregate, plus the INT32 bounds pair of a RANGE frame.
  if (auto const* framed = std::get_if<framed_mode>(&_mode)) {
    auto const per_row =
      memory::saturating_add(16, memory::saturating_mul(framed->plan.outputs.size(), 48));
    return memory::saturating_add(memory::saturating_mul(input_bytes, 2),
                                  memory::saturating_mul(rows, per_row));
  }
  auto const* aggregate_plan = std::get_if<whole_partition_plan>(&_mode);
  auto const* ranking        = std::get_if<ranking_mode>(&_mode);
  auto const* cumulative     = std::get_if<cumulative_mode>(&_mode);
  auto const aggregates      = aggregate_plan ? aggregate_plan->outputs.size() : 0;
  auto const functions       = ranking ? ranking->functions.size() : 0;
  auto const running         = cumulative ? cumulative->aggregates.size() : 0;
  auto const order_keys      = ranking      ? ranking->order.columns.size()
                               : cumulative ? cumulative->order.columns.size()
                                            : 0;
  auto per_row               = memory::saturating_add(128, memory::saturating_mul(aggregates, 128));
  per_row = memory::saturating_add(per_row, memory::saturating_mul(functions, 24));
  // A running aggregate holds a widened argument, the scan result, the filled result and the
  // scattered result.
  per_row = memory::saturating_add(per_row, memory::saturating_mul(running, 128));
  per_row = memory::saturating_add(per_row, memory::saturating_mul(_partition_columns.size(), 32));
  per_row = memory::saturating_add(per_row, memory::saturating_mul(order_keys, 32));
  return memory::saturating_add(memory::saturating_mul(input_bytes, 2),
                                memory::saturating_mul(rows, per_row));
}

std::size_t sirius_physical_window::no_history_peak_memory_estimate(input_stats const& stats) const
{
  // Each nonempty prepared row has at least one byte per column, even with narrow carriers.
  auto rows = stats.bytes / std::max<std::size_t>(_prepared_types.size(), 1);
  return workspace_bytes(rows, stats.bytes);
}

// Evaluates each input bucket and publishes its columns followed by the window results.
std::unique_ptr<operator_data> sirius_physical_window::execute(operator_data const& input,
                                                               ::cuda::stream_ref stream)
{
  nvtx_scoped_range range{"sirius_physical_window::execute"};
  auto const& data = dynamic_cast<pipelineable_operator_data const&>(input);
  auto batches     = data.get_read_only_batches();
  std::vector<std::shared_ptr<cucascade::data_batch>> output;
  for (auto& batch : batches) {
    auto table  = get_cudf_table_view(batch);
    auto& space = *batch.get_memory_space();
    auto mr     = space.get_default_allocator();
    if (static_cast<std::size_t>(table.num_columns()) != _prepared_types.size()) {
      throw std::invalid_argument("Window prepared input width mismatch");
    }
    // Throws only when a known lower bound (input bytes plus fixed-width result bytes) exceeds
    // the memory space's maximum. Size estimates are not used to reject a bucket.
    std::size_t result_width = 0;
    for (std::size_t i = _input_width; i < types.size(); ++i) {
      auto const type = require_cudf_type(types[i]);
      // String extrema retain variable-width values. Offsets alone are a safe lower bound.
      // Their character storage and scratch still use ordinary allocation/OOM accounting.
      auto const width = cudf::is_fixed_width(type) ? cudf::size_of(type) : sizeof(cudf::size_type);
      result_width     = memory::saturating_add(result_width, width);
    }
    auto const input_bytes = batch.get_data()->get_size_in_bytes();
    auto const required    = memory::saturating_add(
      input_bytes,
      memory::saturating_mul(static_cast<std::size_t>(table.num_rows()), result_width));
    if (required > space.get_max_memory()) {
      throw std::runtime_error("Window input and results exceed GPU memory capacity");
    }

    auto columns = std::vector<cudf::column_view>(table.begin(), table.end());
    std::vector<std::unique_ptr<cudf::column>> restored;
    auto restore = [&](cudf::size_type slot) {
      auto const& logical = _prepared_types[slot];
      auto const target   = require_cudf_type(logical);
      auto column         = restore_prepared_key(columns[slot], target, stream, mr);
      if (column) {
        columns[slot] = column->view();
        restored.push_back(std::move(column));
      }
    };
    // Ranking, and the partition and order keys of a running or framed window, only read the
    // equality and the order of the keys, which an exact narrower carrier keeps, so those keys are
    // used as they are. Arguments, and a RANGE offset's order key, are restored to their logical
    // types.
    std::shared_ptr<cudf::table> results = std::visit(
      [&](auto const& mode) -> std::unique_ptr<cudf::table> {
        using mode_type = std::decay_t<decltype(mode)>;
        if constexpr (std::is_same_v<mode_type, ranking_mode>) {
          return evaluate_ranking_window(
            cudf::table_view(columns), _partition_columns, mode.order, mode.functions, stream, mr);
        } else if constexpr (std::is_same_v<mode_type, cumulative_mode>) {
          for (auto const& aggregate : mode.aggregates) {
            restore(aggregate.argument_column);
          }
          return evaluate_cumulative_window(
            cudf::table_view(columns), _partition_columns, mode.order, mode.aggregates, stream, mr);
        } else if constexpr (std::is_same_v<mode_type, whole_partition_plan>) {
          for (auto slot : logical_type_columns(mode)) {
            restore(slot);
          }
          return evaluate_whole_partition_window(mode, cudf::table_view(columns), stream, mr);
        } else {
          for (auto slot : logical_type_columns(mode.plan)) {
            restore(slot);
          }
          return evaluate_framed_window(mode.plan, cudf::table_view(columns), stream, mr);
        }
      },
      _mode);

    // Forward payload in its original carrier and row order, followed by the window results. The
    // hidden columns after the payload are not published.
    std::vector<cudf::size_type> payload(_input_width);
    std::iota(payload.begin(), payload.end(), 0);
    cudf::table_view const visible{{table.select(payload), results->view()}};
    struct window_owner {
      std::shared_ptr<cudf::table> results;
      cucascade::read_only_data_batch input;
    };
    auto bytes = memory::saturating_add(input_bytes, results->alloc_size());
    window_owner owner{std::move(results), std::move(batch)};
    output.push_back(make_data_batch_from_view(
      visible, std::move(owner), bytes, space, stream, batch_telemetry()));
  }
  return std::make_unique<pipelineable_operator_data>(std::move(output));
}

}  // namespace sirius::op
