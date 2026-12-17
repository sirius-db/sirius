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
#include "log/logging.hpp"
#include "op/key_preparation.hpp"
#include "op/sirius_physical_window_endpoint.hpp"
#include "op/window/workspace.hpp"
#include "pipeline/sirius_pipeline.hpp"  // IWYU pragma: keep
#include "sirius/exception.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/utilities/traits.hpp>

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace sirius::op {
namespace {

struct endpoint_window_batch {
  std::optional<displaced_window_frame> frame;
  cudf::size_type local_begin = 0;
  cudf::size_type local_end   = 0;

  [[nodiscard]] cudf::size_type local_rows() const { return local_end - local_begin; }
  [[nodiscard]] bool assembles(cudf::size_type rows) const { return local_rows() != rows; }
};

endpoint_window_batch describe_endpoint_window_batch(framed_window_plan const& plan,
                                                     window_range_index const& index,
                                                     window_range_descriptor const& range)
{
  endpoint_window_batch batch{select_displaced_window_frame(plan)};
  if (batch.frame &&
      std::holds_alternative<framed_window_plan::range_endpoint>(batch.frame->finite)) {
    auto const source = static_cast<std::size_t>(&range - index.descriptors().data());
    auto const& spans = index.fragments().batches[source];
    batch.local_begin = spans.contained_begin;
    batch.local_end   = spans.contained_end;
  }
  return batch;
}

}  // namespace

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
    _partition_columns(plan.input_group_columns()),
    _mode(framed_mode{plan.input_order(), std::move(plan), cut_mode})
{
  auto const& mode      = std::get<framed_mode>(_mode);
  auto const& framed    = mode.plan;
  auto const valid_slot = [&](cudf::size_type slot) {
    return slot >= 0 && static_cast<std::size_t>(slot) < _prepared_types.size();
  };
  bool const missing_cut_keys =
    cut_mode == framed_cut_mode::partition_keys
      ? _partition_columns.empty()
      : (_partition_columns.empty() && mode.input_order.columns.empty());
  if (framed.outputs.empty() || missing_cut_keys ||
      mode.input_order.directions.size() != mode.input_order.columns.size() ||
      mode.input_order.nulls.size() != mode.input_order.columns.size() ||
      !std::all_of(framed.input_columns.begin(), framed.input_columns.end(), valid_slot)) {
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
  if (auto const* framed = std::get_if<framed_mode>(&_mode)) { return framed->input_order; }
  return unordered;
}

framed_window_plan const* sirius_physical_window::framed_plan() const noexcept
{
  if (auto const* framed = std::get_if<framed_mode>(&_mode)) { return &framed->plan; }
  return nullptr;
}

void sirius_physical_window::set_carry_index(std::shared_ptr<window_range_index> index,
                                             bool carry_only)
{
  auto& mode       = std::get<framed_mode>(_mode);
  mode.carry_index = std::move(index);
  mode.carry_only  = carry_only;
}

void sirius_physical_window::use_endpoint_replies(std::shared_ptr<window_range_index> index)
{
  auto& mode            = std::get<framed_mode>(_mode);
  mode.endpoint_replies = true;
  mode.carry_index      = std::move(index);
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
  out.reserve(_partition_columns.size() + framed->input_order.columns.size());
  for (auto const slot : _partition_columns) {
    out.push_back(needs_logical(slot));
  }
  for (auto const slot : framed->input_order.columns) {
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
    if (framed->endpoint_replies) {
      auto const partition = framed->next_partition++;
      if (partition >= port->repo->num_partitions()) { return nullptr; }
      auto positions = port->repo->get_positions(partition);
      if (positions.empty() && partition == 0) { return nullptr; }
      if (positions.empty() || positions.front() != 0) {
        throw internal_exception("Missing primary batch for window reply partition {}", partition);
      }
      auto const ranges      = framed->carry_index->descriptors();
      auto const range_count = ranges.size();
      auto const first_reply = static_cast<std::size_t>(
        std::upper_bound(positions.begin(), positions.end(), range_count) - positions.begin());
      auto const primary_slot = static_cast<std::size_t>(
        std::lower_bound(positions.begin() + 1, positions.end(), partition + 1) -
        positions.begin() - 1);
      std::rotate(positions.begin(), positions.begin() + 1, positions.begin() + primary_slot + 1);
      std::vector<std::shared_ptr<cucascade::data_batch>> batches;
      auto const& range = ranges[partition];
      auto const path   = describe_endpoint_window_batch(framed->plan, *framed->carry_index, range);
      auto const bounded_siblings    = framed->plan.frames.size() > 1;
      auto rows                      = static_cast<std::size_t>(range.rows);
      std::size_t window_input_bytes = 0;
      std::vector<cudf::size_type> reply_offsets;
      for (auto const position : positions) {
        auto batch = port->repo->pop_data_batch_by_position(position, partition);
        if (!batch) { throw internal_exception("Missing endpoint reply slot {}", position); }
        if (position > range_count) {
          reply_offsets.push_back(decode_window_endpoint_slot(range_count, position).row);
        } else if (!path.frame || bounded_siblings) {
          auto const stats   = get_batch_rows_and_bytes(*batch);
          window_input_bytes = memory::saturating_add(window_input_bytes, stats.bytes);
          if (position != 0) {
            rows = memory::saturating_add(rows, stats.rows.value_or(ranges[position - 1].rows));
          }
        }
        batches.push_back(std::move(batch));
      }
      std::size_t workspace = 0;
      if (path.frame) {
        auto const& requests = framed->plan.frames[path.frame->index].requests;
        auto const assembly  = path.assembles(range.rows)
                                 ? estimate_window_state_bytes(framed->plan, requests, range.rows)
                                 : 0;
        auto const finalization = estimate_window_finalization(framed->plan, range.rows);
        workspace               = finalization;
        std::size_t restoration = 0;
        if (path.local_rows() != 0 || bounded_siblings) {
          auto const layout = describe_window_workspace(
            framed->plan, _prepared_types, *batches[primary_slot], range.rows);
          restoration = layout.restoration_bytes;
          workspace   = memory::saturating_add(restoration, workspace);
          if (path.local_rows() != 0) {
            auto const local = estimate_local_window_range(
              framed->plan, requests, layout, path.local_rows(), path.frame->side);
            workspace = std::max(
              workspace,
              memory::saturating_add(restoration, memory::saturating_add(assembly, local)));
          }
        }
        if (bounded_siblings) {
          // Bounded siblings can concatenate ghosts and use a rolling evaluator. Retain
          // the conservative framed estimate for that phase with the displaced states live.
          auto const displaced_states =
            estimate_window_state_bytes(framed->plan, requests, range.rows);
          workspace = std::max(
            workspace,
            memory::saturating_add(
              restoration,
              memory::saturating_add(displaced_states, workspace_bytes(rows, window_input_bytes))));
        }
        SIRIUS_LOG_TRACE(
          "Window endpoint assembly admission batch {} rows {} contained {} assembly {} "
          "restoration {} finalization {} workspace {}",
          partition,
          range.rows,
          path.local_rows(),
          assembly,
          restoration,
          finalization,
          workspace);
      } else {
        workspace = workspace_bytes(rows, window_input_bytes);
      }
      return std::make_unique<window_framed_task_data>(std::move(batches),
                                                       primary_slot,
                                                       &range,
                                                       nullptr,
                                                       first_reply,
                                                       workspace,
                                                       std::move(reply_offsets));
    }
    std::span<window_range_descriptor const> ranges;
    if (framed->carry_index) {
      if (!framed->carries) {
        framed->carry_index->finalize();
        framed->carries = scan_window_group_carries({_partition_columns, framed->input_order},
                                                    framed->plan,
                                                    framed->carry_index->descriptors());
      }
      ranges = framed->carry_index->descriptors();
    }
    if (framed->carry_only) {
      if (framed->next_partition >= ranges.size()) { return nullptr; }
      auto const i      = framed->next_partition++;
      auto const& range = ranges[i];
      auto batch        = port->repo->pop_data_batch_by_position(range.position);
      if (!batch) {
        throw internal_exception("Window carry repository is missing position {}", range.position);
      }
      return std::make_unique<window_framed_task_data>(
        std::vector<std::shared_ptr<cucascade::data_batch>>{std::move(batch)},
        0,
        &range,
        &framed->carries->at(i));
    }
    while (framed->next_partition < port->repo->num_partitions()) {
      auto const p         = framed->next_partition++;
      auto const positions = port->repo->get_positions(p);
      if (positions.empty()) { continue; }
      std::vector<std::shared_ptr<cucascade::data_batch>> batches;
      batches.reserve(positions.size());
      std::optional<std::size_t> primary_slot;
      for (std::size_t i = 0; i < positions.size(); ++i) {
        if (positions[i] == p) { primary_slot = i; }
        auto batch = port->repo->pop_data_batch_by_position(positions[i], p);
        if (!batch) {
          throw internal_exception(
            "Window repository partition {} lost position {}", p, positions[i]);
        }
        batches.push_back(std::move(batch));
      }
      if (!primary_slot) {
        throw internal_exception("Window repository partition {} is missing its primary batch", p);
      }
      if (framed->carry_index) {
        auto const range =
          std::lower_bound(ranges.begin(),
                           ranges.end(),
                           p,
                           [](window_range_descriptor const& descriptor, std::size_t position) {
                             return descriptor.position < position;
                           });
        if (range == ranges.end() || range->position != p) {
          throw internal_exception("Window carry index is missing position {}", p);
        }
        return std::make_unique<window_framed_task_data>(
          std::move(batches),
          *primary_slot,
          &*range,
          &framed->carries->at(static_cast<std::size_t>(range - ranges.begin())));
      }
      return std::make_unique<window_framed_task_data>(std::move(batches), *primary_slot);
    }
    return nullptr;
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
  // Unknown row metadata falls back to a bound of one byte per prepared column.
  auto const rows =
    stats.rows.value_or(stats.bytes / std::max<std::size_t>(_prepared_types.size(), 1));
  return workspace_bytes(rows, stats.bytes);
}

std::unique_ptr<operator_data> sirius_physical_window::execute_framed_partition(
  window_framed_task_data const& task_data, ::cuda::stream_ref stream)
{
  auto const& framed      = std::get<framed_mode>(_mode);
  auto ro_batches         = task_data.get_read_only_batches();
  auto const primary_slot = task_data.primary_slot();
  if (primary_slot >= ro_batches.size()) {
    throw internal_exception(
      "Window task primary slot {} exceeds batch count {}", primary_slot, ro_batches.size());
  }
  auto& primary_ro = ro_batches[primary_slot];
  // INVARIANT: all input batches arrive on target_space via
  // gpu_pipeline_task::execute -> pipelineable_operator_data::prepare_for_processing
  // -> lock_or_prepare_batch.
  // See docs/super-sirius/pipeline-execution.md "Per-task-device contract under SCHED-RR".
  auto& space = *primary_ro.get_memory_space();
  auto mr     = space.get_default_allocator();
  for (auto const& ro : ro_batches) {
    ro.get_data()->cast<cucascade::gpu_table_representation>().wait_for_writer(stream);
  }

  auto const primary_table = get_cudf_table_view(primary_ro);
  if (static_cast<std::size_t>(primary_table.num_columns()) != _prepared_types.size()) {
    throw std::invalid_argument("Window prepared input width mismatch");
  }
  auto const cursor_rows = primary_table.num_rows();
  if (cursor_rows == 0) {
    return std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{});
  }

  std::size_t result_width = 0;
  for (std::size_t i = _input_width; i < types.size(); ++i) {
    auto const type  = require_cudf_type(types[i]);
    auto const width = cudf::is_fixed_width(type) ? cudf::size_of(type) : sizeof(cudf::size_type);
    result_width     = memory::saturating_add(result_width, width);
  }
  std::size_t input_bytes = 0;
  for (auto const& ro : ro_batches) {
    input_bytes = memory::saturating_add(input_bytes, ro.get_data()->get_size_in_bytes());
  }
  auto const required = memory::saturating_add(
    input_bytes, memory::saturating_mul(static_cast<std::size_t>(cursor_rows), result_width));
  if (required > space.get_max_memory()) {
    throw std::runtime_error("Window input and results exceed GPU memory capacity");
  }

  auto const evaluate = [&]() -> std::unique_ptr<cudf::table> {
    auto const first_reply = task_data.first_reply().value_or(ro_batches.size());
    std::optional<framed_window_plan> bounded;
    std::vector<std::unique_ptr<cudf::column>> states;
    auto const path =
      framed.endpoint_replies
        ? describe_endpoint_window_batch(framed.plan, *framed.carry_index, *task_data.range())
        : endpoint_window_batch{};
    auto const& displaced = path.frame;
    auto const set_states = [&](std::unique_ptr<cudf::table> table) {
      auto compact         = table->release();
      auto const& requests = framed.plan.frames[displaced->index].requests;
      states.resize(framed.plan.requests.size());
      for (std::size_t r = 0; r < requests.size(); ++r) {
        states[requests[r]] = std::move(compact[r]);
      }
    };
    if (displaced) {
      if (path.assembles(cursor_rows)) {
        auto const& requests = framed.plan.frames[displaced->index].requests;
        std::vector<cudf::table_view> replies;
        for (std::size_t i = first_reply; i < ro_batches.size(); ++i) {
          replies.push_back(get_cudf_table_view(ro_batches[i]));
        }
        bool const ordinal = std::holds_alternative<frame_row_offset>(displaced->finite);
        set_states(assemble_window_interval_replies(framed.plan,
                                                    requests,
                                                    replies,
                                                    task_data.reply_offsets(),
                                                    cursor_rows,
                                                    stream,
                                                    mr,
                                                    ordinal));
        if (path.local_rows() == 0 && framed.plan.frames.size() == 1) {
          return std::make_unique<cudf::table>(
            detail::make_window_outputs(framed.plan, std::move(states), stream, mr));
        }
      }
      bounded = framed.plan;
      bounded->frames.erase(bounded->frames.begin() + displaced->index);
    }
    auto const selected = primary_table.select(framed.plan.input_columns);
    std::vector<cudf::column_view> active_cols(selected.begin(), selected.end());
    std::vector<std::unique_ptr<cudf::column>> restored_owners;
    for (auto const d : active_logical_type_columns(framed.plan)) {
      auto const orig   = framed.plan.input_columns.at(static_cast<std::size_t>(d));
      auto const target = require_cudf_type(_prepared_types[static_cast<std::size_t>(orig)]);
      if (auto col = restore_prepared_key(active_cols[d], target, stream, mr)) {
        active_cols[d] = col->view();
        restored_owners.push_back(std::move(col));
      }
    }
    cudf::table_view const primary_active(active_cols);
    if (path.local_rows() != 0) {
      auto const& endpoint  = std::get<framed_window_plan::range_endpoint>(displaced->finite);
      auto const& requests  = framed.plan.frames[displaced->index].requests;
      auto const local_rows = path.local_rows();
      auto const local =
        local_rows == cursor_rows
          ? primary_active
          : cudf::slice(primary_active, {path.local_begin, path.local_end}, stream).front();
      auto local_states = evaluate_local_window_range(
        framed.plan, local, requests, endpoint, displaced->side, task_data, space, stream, mr);
      if (local_rows == cursor_rows) {
        set_states(std::move(local_states));
      } else {
        auto const columns = local_states->view();
        for (std::size_t i = 0; i < requests.size(); ++i) {
          auto& dest        = *states[requests[i]];
          auto const source = columns.column(i);
          // The router omits this span, so reply assembly left it entirely NULL.
          auto const null_count = dest.null_count() - local_rows + source.null_count();
          auto target           = dest.mutable_view();
          cudf::copy_range_in_place(source, target, 0, local_rows, path.local_begin, stream, mr);
          dest.set_null_count(null_count);
        }
      }
      if (bounded->frames.empty()) {
        return std::make_unique<cudf::table>(
          detail::make_window_outputs(framed.plan, std::move(states), stream, mr));
      }
    }

    constexpr auto row_limit =
      static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max());
    std::vector<cudf::table_view> slice_views;
    slice_views.reserve(first_reply);
    std::size_t total_rows        = 0;
    cudf::size_type cursor_offset = 0;
    for (std::size_t i = 0; i < first_reply; ++i) {
      auto const view = (i == primary_slot) ? primary_active : get_cudf_table_view(ro_batches[i]);
      auto const rows = static_cast<std::size_t>(view.num_rows());
      if (rows > row_limit - total_rows) {
        throw std::overflow_error("Window concatenated input exceeds cuDF row limit");
      }
      if (i < primary_slot) { cursor_offset += view.num_rows(); }
      total_rows += rows;
      slice_views.push_back(view);
    }

    std::unique_ptr<cudf::table> concat_table;
    cudf::table_view eval_view = slice_views.front();
    if (slice_views.size() > 1) {
      concat_table = cudf::concatenate(slice_views, stream, mr);
      eval_view    = concat_table->view();
    }
    if (bounded) {
      return finish_active_framed_window(
        *bounded, eval_view, cursor_offset, cursor_rows, stream, mr, std::move(states));
    }
    return evaluate_active_framed_window(framed.plan,
                                         eval_view,
                                         cursor_offset,
                                         cursor_rows,
                                         stream,
                                         mr,
                                         task_data.range(),
                                         task_data.carries(),
                                         primary_active);
  };
  std::shared_ptr<cudf::table> results = evaluate();

  for (std::size_t i = 0; i < ro_batches.size(); ++i) {
    if (i != primary_slot) { ro_batches[i].record_reader_event(stream); }
  }

  std::vector<cudf::size_type> payload(_input_width);
  std::iota(payload.begin(), payload.end(), 0);
  cudf::table_view const visible{{primary_table.select(payload), results->view()}};
  struct window_owner {
    std::shared_ptr<cudf::table> results;
    cucascade::read_only_data_batch input;
    void record_reader_event(::cuda::stream_ref s) const { input.record_reader_event(s); }
  };
  auto const primary_bytes = primary_ro.get_data()->get_size_in_bytes();
  auto const out_bytes     = memory::saturating_add(primary_bytes, results->alloc_size());
  window_owner owner{std::move(results), std::move(primary_ro)};
  auto out_batch = make_data_batch_from_view(
    visible, std::move(owner), out_bytes, space, stream, batch_telemetry());
  return std::make_unique<pipelineable_operator_data>(
    std::vector<std::shared_ptr<cucascade::data_batch>>{std::move(out_batch)});
}

// Evaluates each input bucket and publishes its columns followed by the window results.
std::unique_ptr<operator_data> sirius_physical_window::execute(operator_data const& input,
                                                               ::cuda::stream_ref stream)
{
  nvtx_scoped_range range{"sirius_physical_window::execute"};
  if (auto const* framed_data = dynamic_cast<window_framed_task_data const*>(&input)) {
    return execute_framed_partition(*framed_data, stream);
  }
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
      void record_reader_event(::cuda::stream_ref s) const { input.record_reader_event(s); }
    };
    auto bytes = memory::saturating_add(input_bytes, results->alloc_size());
    window_owner owner{std::move(results), std::move(batch)};
    output.push_back(make_data_batch_from_view(
      visible, std::move(owner), bytes, space, stream, batch_telemetry()));
  }
  return std::make_unique<pipelineable_operator_data>(std::move(output));
}

}  // namespace sirius::op
