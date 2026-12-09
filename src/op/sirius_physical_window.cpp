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
#include "pipeline/batch_lock_utils.hpp"
#include "pipeline/sirius_pipeline.hpp"  // IWYU pragma: keep
#include "sirius/exception.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/error.hpp>

#include <cucascade/memory/error.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <cucascade/utils/overloaded.hpp>

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>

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
      cut_mode == framed_cut_mode::full_key})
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
    auto const descs      = framed->range_index->descriptors();
    std::size_t max_neigh = 0;
    std::size_t ghost_sum = 0;
    for (auto const& [idx, _] : claimed->neighbours) {
      max_neigh = std::max(max_neigh, descs[idx].bytes);
      ghost_sum = memory::saturating_add(ghost_sum, descs[idx].bytes / 2);
    }
    auto const admission = memory::saturating_add(descs[claimed->primary_index].bytes,
                                                  memory::saturating_add(max_neigh, ghost_sum));
    return std::make_unique<window_cursor_task_data>(claimed->primary_index,
                                                     std::move(claimed->primary_batch),
                                                     std::move(claimed->neighbours),
                                                     admission);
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

namespace {

struct window_row_limit_exceeded : std::exception {};

struct active_framed_layout {
  std::vector<cudf::size_type> active_slots;
  std::vector<std::optional<cudf::data_type>> restore_active;
  framed_window_plan active_plan;
};

active_framed_layout make_active_framed_layout(framed_window_plan const& plan,
                                               duckdb::vector<logical_type> const& prepared_types)
{
  std::vector<cudf::size_type> slots;
  auto const add = [&](cudf::size_type slot) {
    if (std::find(slots.begin(), slots.end(), slot) == slots.end()) { slots.push_back(slot); }
  };
  for (auto const s : plan.group_columns) {
    add(s);
  }
  for (auto const s : plan.order.columns) {
    add(s);
  }
  for (auto const s : plan.argument_columns) {
    add(s);
  }
  for (auto const& val : plan.values) {
    add(val.input_column);
  }
  std::sort(slots.begin(), slots.end());

  auto const remap = [&](cudf::size_type slot) {
    auto const it = std::lower_bound(slots.begin(), slots.end(), slot);
    return static_cast<cudf::size_type>(it - slots.begin());
  };

  auto remapped = plan;
  for (auto& s : remapped.group_columns) {
    s = remap(s);
  }
  for (auto& s : remapped.order.columns) {
    s = remap(s);
  }
  for (auto& s : remapped.argument_columns) {
    s = remap(s);
  }
  for (auto& val : remapped.values) {
    val.input_column = remap(val.input_column);
  }

  auto const logical_cols = logical_type_columns(plan);
  std::vector<std::optional<cudf::data_type>> restore_active;
  restore_active.reserve(slots.size());
  for (auto const slot : slots) {
    if (std::find(logical_cols.begin(), logical_cols.end(), slot) != logical_cols.end()) {
      restore_active.push_back(require_cudf_type(prepared_types[static_cast<std::size_t>(slot)]));
    } else {
      restore_active.push_back(std::nullopt);
    }
  }
  return {std::move(slots), std::move(restore_active), std::move(remapped)};
}

std::size_t fixed_width_lower_bound(std::vector<cudf::data_type> const& types)
{
  std::size_t total = 0;
  for (auto const& type : types) {
    auto const width = cudf::is_fixed_width(type) ? cudf::size_of(type) : sizeof(cudf::size_type);
    total            = memory::saturating_add(total, width);
  }
  return total;
}

}  // namespace

std::unique_ptr<operator_data> sirius_physical_window::execute_framed_cursor(
  window_cursor_task_data const& task_data, ::cuda::stream_ref stream)
{
  auto const& framed = std::get<framed_mode>(_mode);
  if (!framed.range_index || !framed.range_index->is_finalized()) {
    throw internal_exception("Full-key framed window executed before its range index finalized");
  }
  auto const descs   = framed.range_index->descriptors();
  auto const primary = task_data.primary_index();
  if (primary >= descs.size()) {
    throw internal_exception(
      "Primary cursor index {} exceeds finalized descriptor count {}", primary, descs.size());
  }

  auto primary_batches = task_data.get_read_only_batches();
  if (primary_batches.size() != 1) {
    throw internal_exception("Full-key framed window task expects one primary batch");
  }
  auto& primary_ro = primary_batches.front();
  // INVARIANT: all input batches arrive on target_space via
  // gpu_pipeline_task::execute -> pipelineable_operator_data::prepare_for_processing
  // -> lock_or_prepare_batch.
  // See docs/super-sirius/pipeline-execution.md "Per-task-device contract under SCHED-RR".
  auto& space = *primary_ro.get_memory_space();
  auto mr     = space.get_default_allocator();
  primary_ro.get_data()->cast<cucascade::gpu_table_representation>().wait_for_writer(stream);

  auto const primary_table = get_cudf_table_view(primary_ro);
  if (static_cast<std::size_t>(primary_table.num_columns()) != _prepared_types.size()) {
    throw std::invalid_argument("Window prepared input width mismatch");
  }
  auto const n_primary = primary_table.num_rows();
  if (n_primary == 0) {
    return std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{});
  }

  std::vector<cudf::data_type> result_cudf_types;
  for (std::size_t i = _input_width; i < types.size(); ++i) {
    result_cudf_types.push_back(require_cudf_type(types[i]));
  }
  auto const result_row_width = fixed_width_lower_bound(result_cudf_types);
  auto const primary_bytes    = primary_ro.get_data()->get_size_in_bytes();
  auto const max_memory       = _max_cursor_bytes_override.value_or(space.get_max_memory());
  auto const max_rows         = _max_cursor_rows_override.value_or(
    static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()));

  // Build active-column plan and restore active columns on primary once.
  auto const active_layout = make_active_framed_layout(framed.plan, _prepared_types);
  std::vector<std::unique_ptr<cudf::column>> primary_restored_owners;
  std::vector<cudf::column_view> primary_full_cols(primary_table.begin(), primary_table.end());
  for (std::size_t i = 0; i < active_layout.active_slots.size(); ++i) {
    if (!active_layout.restore_active[i]) { continue; }
    auto const slot = active_layout.active_slots[i];
    if (auto col = restore_prepared_key(
          primary_full_cols[slot], *active_layout.restore_active[i], stream, mr)) {
      primary_full_cols[slot] = col->view();
      primary_restored_owners.push_back(std::move(col));
    }
  }
  cudf::table_view const primary_restored_table(primary_full_cols);
  auto const primary_active_view = primary_restored_table.select(active_layout.active_slots);

  std::vector<cudf::data_type> active_cudf_types;
  active_cudf_types.reserve(active_layout.active_slots.size());
  for (cudf::size_type c = 0; c < primary_active_view.num_columns(); ++c) {
    active_cudf_types.push_back(primary_active_view.column(c).type());
  }
  auto const active_row_width = fixed_width_lower_bound(active_cudf_types);
  auto const rolling_per_row =
    memory::saturating_add(16, memory::saturating_mul(framed.plan.outputs.size(), 48));

  window_key_spec const key_spec{framed.plan.group_columns, framed.plan.order};
  auto const full_key_cols = key_spec.columns();

  std::unordered_map<std::size_t, std::shared_ptr<cucascade::data_batch>> neighbour_map;
  neighbour_map.reserve(task_data.neighbours().size());
  for (auto const& [idx, handle] : task_data.neighbours()) {
    neighbour_map.emplace(idx, handle);
  }

  auto& progress = task_data.progress();
  if (!progress.initialized) {
    progress.initialized = true;
    progress.pending_cursors.push_back(
      {0, n_primary, descs[primary].first_key, descs[primary].last_key});
  }

  auto const scale_bytes = [](std::size_t bytes, cudf::size_type part, cudf::size_type whole) {
    if (whole <= 0 || part <= 0) { return std::size_t{0}; }
    return static_cast<std::size_t>(
      (static_cast<unsigned __int128>(bytes) * static_cast<unsigned __int128>(part) +
       static_cast<unsigned __int128>(whole) - 1) /
      static_cast<unsigned __int128>(whole));
  };

  auto const split_top_cursor = [&] {
    auto cur = std::move(progress.pending_cursors.back());
    progress.pending_cursors.pop_back();
    _subdivision_count.fetch_add(1, std::memory_order_relaxed);
    auto const mid = cur.begin_row + (cur.end_row - cur.begin_row) / 2;
    auto [left_last, right_first] =
      extract_endpoint_keys(primary_restored_table, full_key_cols, mid - 1, mid + 1, stream, mr);
    progress.pending_cursors.push_back(
      {mid, cur.end_row, std::move(right_first), std::move(cur.last_key)});
    progress.pending_cursors.push_back(
      {cur.begin_row, mid, std::move(cur.first_key), std::move(left_last)});
  };

  std::vector<cudf::size_type> payload_slots(_input_width);
  std::iota(payload_slots.begin(), payload_slots.end(), 0);
  auto const primary_payload_view = primary_table.select(payload_slots);

  struct window_owner {
    std::shared_ptr<cudf::table> results;
    cucascade::read_only_data_batch input;
    void record_reader_event(::cuda::stream_ref s) const { input.record_reader_event(s); }
  };

  while (!progress.pending_cursors.empty()) {
    auto const& cur = progress.pending_cursors.back();

    // Build ordered segment list around `cur`.
    std::vector<window_cursor_segment> segments;
    segments.reserve(descs.size() + 2);
    for (std::size_t b = 0; b < primary; ++b) {
      segments.push_back(
        {b, 0, descs[b].rows, descs[b].bytes, descs[b].first_key, descs[b].last_key});
    }
    if (cur.begin_row > 0) {
      auto [prefix_last, _] = extract_endpoint_keys(
        primary_restored_table, full_key_cols, cur.begin_row - 1, cur.begin_row, stream, mr);
      segments.push_back({primary,
                          0,
                          cur.begin_row,
                          scale_bytes(primary_bytes, cur.begin_row, n_primary),
                          descs[primary].first_key,
                          std::move(prefix_last)});
    }
    auto const cursor_seg_idx = segments.size();
    segments.push_back({primary,
                        cur.begin_row,
                        cur.end_row,
                        scale_bytes(primary_bytes, cur.rows(), n_primary),
                        cur.first_key,
                        cur.last_key});
    if (cur.end_row < n_primary) {
      auto [suffix_first, _] = extract_endpoint_keys(
        primary_restored_table, full_key_cols, cur.end_row, cur.end_row + 1, stream, mr);
      segments.push_back({primary,
                          cur.end_row,
                          n_primary,
                          scale_bytes(primary_bytes, n_primary - cur.end_row, n_primary),
                          std::move(suffix_first),
                          descs[primary].last_key});
    }
    for (std::size_t b = primary + 1; b < descs.size(); ++b) {
      segments.push_back(
        {b, 0, descs[b].rows, descs[b].bytes, descs[b].first_key, descs[b].last_key});
    }

    auto const planned = plan_window_interval(
      std::move(segments), cursor_seg_idx, framed.plan, framed.allow_detached_rows);

    // Budget check before accumulating ghost slices.
    std::size_t const base_live =
      memory::saturating_add(primary_bytes, progress.completed_result_bytes);
    std::size_t const min_cur_required = memory::saturating_add(
      base_live, memory::saturating_mul(static_cast<std::size_t>(cur.rows()), result_row_width));
    if (cur.rows() == 1 && min_cur_required > max_memory) {
      throw std::runtime_error("Window one-row cursor exceeds GPU memory capacity");
    }

    std::size_t max_neighbour_bytes = 0;
    for (auto const b : planned.claimed_batches) {
      if (b != primary) { max_neighbour_bytes = std::max(max_neighbour_bytes, descs[b].bytes); }
    }
    std::size_t const ghost_rows =
      planned.conservative_total_rows > static_cast<std::size_t>(cur.rows())
        ? planned.conservative_total_rows - static_cast<std::size_t>(cur.rows())
        : 0;
    std::size_t const retained_ghost_bytes = memory::saturating_mul(ghost_rows, active_row_width);
    std::size_t const concat_bytes =
      planned.requests.empty()
        ? 0
        : memory::saturating_mul(planned.conservative_total_rows, active_row_width);
    std::size_t const eval_workspace = memory::saturating_add(
      memory::saturating_mul(planned.conservative_total_rows, rolling_per_row),
      memory::saturating_mul(static_cast<std::size_t>(cur.rows()), result_row_width));
    std::size_t const estimated_peak = memory::saturating_add(
      memory::saturating_add(base_live, retained_ghost_bytes),
      std::max(max_neighbour_bytes, memory::saturating_add(concat_bytes, eval_workspace)));

    if (cur.rows() > 1 &&
        (planned.conservative_total_rows > max_rows || estimated_peak > max_memory)) {
      split_top_cursor();
      continue;
    }

    try {
      std::vector<window_resolved_slice> all_slices;
      std::vector<std::unique_ptr<cudf::table>> owned_slices;
      std::vector<cudf::table_view> slice_views;
      std::size_t running_rows = 0;

      for (auto const b : planned.claimed_batches) {
        if (b == primary) {
          auto b_slices = resolve_batch_slices_on_device(
            planned, framed.plan, primary, primary_restored_table, stream, mr);
          for (auto const& s : b_slices) {
            running_rows = memory::saturating_add(running_rows, static_cast<std::size_t>(s.rows()));
            if (running_rows > max_rows) { throw window_row_limit_exceeded{}; }
            auto const sub_view =
              cudf::slice(primary_active_view, {s.begin_row, s.end_row}, stream).front();
            if (planned.claimed_batches.size() == 1 && b_slices.size() == 1) {
              slice_views.push_back(sub_view);
            } else {
              owned_slices.push_back(std::make_unique<cudf::table>(sub_view, stream, mr));
              slice_views.push_back(owned_slices.back()->view());
            }
            all_slices.push_back(s);
          }
          continue;
        }

        auto const neigh_it = neighbour_map.find(b);
        if (neigh_it == neighbour_map.end() || !neigh_it->second) {
          throw internal_exception("Window task is missing claimed neighbour batch {}", b);
        }
        auto locked = pipeline::lock_and_prepare_batch(neigh_it->second, &space, stream);
        if (!locked) {
          throw internal_exception("Window task failed to prepare neighbour batch {}", b);
        }
        std::shared_ptr<cucascade::data_batch> clone_keepalive;
        cucascade::read_only_data_batch neigh_ro = std::visit(
          cucascade::utils::overloaded{
            [](pipeline::lock_to_existing_batch& existing) { return std::move(existing.ro_lock); },
            [&clone_keepalive](pipeline::lock_to_new_batch& cloned) {
              clone_keepalive = std::move(cloned.new_batch);
              return std::move(cloned.ro_lock);
            }},
          *locked);

        neigh_ro.get_data()->cast<cucascade::gpu_table_representation>().wait_for_writer(stream);
        auto const neigh_raw = get_cudf_table_view(neigh_ro);
        if (static_cast<std::size_t>(neigh_raw.num_columns()) != _prepared_types.size()) {
          throw std::invalid_argument("Window neighbour prepared input width mismatch");
        }
        std::vector<std::unique_ptr<cudf::column>> neigh_key_restored;
        std::vector<cudf::column_view> neigh_cols(neigh_raw.begin(), neigh_raw.end());
        for (std::size_t i = 0; i < active_layout.active_slots.size(); ++i) {
          if (!active_layout.restore_active[i]) { continue; }
          auto const slot = active_layout.active_slots[i];
          // Restore order keys needed before boundary search; argument columns are restored only on
          // the trimmed slice below.
          if (std::find(full_key_cols.begin(), full_key_cols.end(), slot) != full_key_cols.end()) {
            if (auto col = restore_prepared_key(
                  neigh_cols[slot], *active_layout.restore_active[i], stream, mr)) {
              neigh_cols[slot] = col->view();
              neigh_key_restored.push_back(std::move(col));
            }
          }
        }
        cudf::table_view const neigh_table(neigh_cols);
        auto b_slices =
          resolve_batch_slices_on_device(planned, framed.plan, b, neigh_table, stream, mr);

        for (auto const& s : b_slices) {
          running_rows = memory::saturating_add(running_rows, static_cast<std::size_t>(s.rows()));
          if (running_rows > max_rows) { throw window_row_limit_exceeded{}; }
          auto const sub_view =
            cudf::slice(
              neigh_table.select(active_layout.active_slots), {s.begin_row, s.end_row}, stream)
              .front();
          std::vector<std::unique_ptr<cudf::column>> slice_cols;
          slice_cols.reserve(static_cast<std::size_t>(sub_view.num_columns()));
          for (std::size_t i = 0; i < active_layout.active_slots.size(); ++i) {
            auto const col_view = sub_view.column(static_cast<cudf::size_type>(i));
            if (active_layout.restore_active[i]) {
              if (auto widened =
                    restore_prepared_key(col_view, *active_layout.restore_active[i], stream, mr)) {
                slice_cols.push_back(std::move(widened));
                continue;
              }
            }
            slice_cols.push_back(std::make_unique<cudf::column>(col_view, stream, mr));
          }
          owned_slices.push_back(std::make_unique<cudf::table>(std::move(slice_cols)));
          slice_views.push_back(owned_slices.back()->view());
          all_slices.push_back(s);
        }

        neigh_ro.record_reader_event(stream);
        stream.sync();
        // `neigh_ro` and any temporary cross-GPU `clone_keepalive` release here, before the next
        // neighbour is rehydrated.
      }

      auto const resolved =
        finalize_resolved_window_slices(planned, descs, framed.plan, std::move(all_slices));
      if (static_cast<std::size_t>(resolved.total_rows) > max_rows) {
        throw window_row_limit_exceeded{};
      }

      std::unique_ptr<cudf::table> concat_table;
      cudf::table_view eval_view;
      if (slice_views.size() == 1) {
        eval_view = slice_views.front();
      } else {
        concat_table = cudf::concatenate(slice_views, stream, mr);
        slice_views.clear();
        owned_slices.clear();
        eval_view = concat_table->view();
      }

      auto const adjusted_plan =
        apply_detached_row_shifts(active_layout.active_plan, resolved.detached_row_shifts);
      std::shared_ptr<cudf::table> compacted_results = evaluate_framed_window(
        adjusted_plan, eval_view, resolved.cursor_offset, resolved.cursor_rows, stream, mr);
      concat_table.reset();
      owned_slices.clear();

      auto const payload_slice =
        (cur.begin_row == 0 && cur.end_row == n_primary)
          ? primary_payload_view
          : cudf::slice(primary_payload_view, {cur.begin_row, cur.end_row}, stream).front();
      cudf::table_view const visible{{payload_slice, compacted_results->view()}};
      auto const result_alloc = compacted_results->alloc_size();
      auto const batch_bytes =
        memory::saturating_add(scale_bytes(primary_bytes, cur.rows(), n_primary), result_alloc);
      window_owner owner{std::move(compacted_results), primary_ro};
      auto out_batch = make_data_batch_from_view(
        visible, std::move(owner), batch_bytes, space, stream, batch_telemetry());
      stream.sync();

      progress.completed_outputs.push_back(std::move(out_batch));
      progress.completed_result_bytes =
        memory::saturating_add(progress.completed_result_bytes, result_alloc);
      progress.pending_cursors.pop_back();
    } catch (window_row_limit_exceeded const&) {
      stream.sync();
      if (cur.rows() <= 1) {
        throw std::runtime_error("Window one-row cursor exceeds cuDF row limit");
      }
      split_top_cursor();
    } catch (std::overflow_error const& err) {
      // Distinguish slice row-count overflow from DECIMAL(38) SQL sum overflow.
      if (std::string_view(err.what()).find("row limit") == std::string_view::npos) { throw; }
      stream.sync();
      if (cur.rows() <= 1) {
        throw std::runtime_error("Window one-row cursor exceeds cuDF row limit");
      }
      split_top_cursor();
    } catch (rmm::out_of_memory const& oom) {
      (void)cudaStreamSynchronize(stream.get());
      (void)cudaGetLastError();
      if (cur.rows() > 1) {
        split_top_cursor();
        continue;
      }
      auto* adaptor             = space.get_memory_resource_of<cucascade::memory::Tier::GPU>();
      bool const tracked_stream = adaptor && adaptor->is_stream_tracked(stream);
      if (auto const* cc_oom =
            dynamic_cast<cucascade::memory::cucascade_out_of_memory const*>(&oom);
          cc_oom && adaptor) {
        auto const own_needed = memory::saturating_add(
          base_live,
          memory::saturating_add(adaptor->get_allocated_bytes(stream), cc_oom->requested_bytes));
        if (own_needed > max_memory) {
          throw std::runtime_error("Window one-row cursor exceeds GPU memory capacity");
        }
      }
      if (!tracked_stream || _max_cursor_bytes_override.has_value()) {
        throw std::runtime_error("Window one-row cursor exceeds GPU memory capacity");
      }
      throw;
    }
  }

  return std::make_unique<pipelineable_operator_data>(std::move(progress.completed_outputs));
}

// Evaluates each input bucket and publishes its columns followed by the window results.
std::unique_ptr<operator_data> sirius_physical_window::execute(operator_data const& input,
                                                               ::cuda::stream_ref stream)
{
  nvtx_scoped_range range{"sirius_physical_window::execute"};
  if (auto const* cursor_data = dynamic_cast<window_cursor_task_data const*>(&input)) {
    return execute_framed_cursor(*cursor_data, stream);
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
    };
    auto bytes = memory::saturating_add(input_bytes, results->alloc_size());
    window_owner owner{std::move(results), std::move(batch)};
    output.push_back(make_data_batch_from_view(
      visible, std::move(owner), bytes, space, stream, batch_telemetry()));
  }
  return std::make_unique<pipelineable_operator_data>(std::move(output));
}

}  // namespace sirius::op
