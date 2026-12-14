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

#include "op/sirius_physical_window_ghost_slice.hpp"

#include "data/data_batch_utils.hpp"
#include "op/key_preparation.hpp"
#include "pipeline/sirius_pipeline.hpp"  // IWYU pragma: keep
#include "sirius/exception.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace sirius::op {

sirius_physical_window_ghost_slice::sirius_physical_window_ghost_slice(
  duckdb::vector<logical_type> prepared_types,
  std::size_t estimated_cardinality,
  framed_window_plan plan,
  std::shared_ptr<window_range_index> range_index)
  : sirius_physical_operator(TYPE, prepared_types, estimated_cardinality),
    _prepared_types(std::move(prepared_types)),
    _plan(std::move(plan)),
    _active_layout(make_active_framed_layout(_plan, _prepared_types)),
    _range_index(std::move(range_index))
{
  if (!_range_index) {
    throw std::invalid_argument(
      "[sirius_physical_window_ghost_slice] range index must not be null");
  }
}

std::unique_ptr<operator_data> sirius_physical_window_ghost_slice::get_next_task_input_data()
{
  std::lock_guard<std::mutex> guard(lock);
  auto const* port = get_port("default");
  if (port->type == MemoryBarrierType::FULL && port->src_pipeline &&
      !port->src_pipeline->is_pipeline_finished()) {
    return nullptr;
  }
  if (!_source_plans) {
    _range_index->finalize();
    _source_plans.emplace(build_source_ghost_plans(_range_index->descriptors(), _plan));
  }
  auto const descs = _range_index->descriptors();
  if (_next_source_index >= descs.size()) { return nullptr; }
  auto const b   = _next_source_index++;
  auto const pos = descs[b].position;
  auto batch     = port->repo->pop_data_batch_by_position(pos);
  if (!batch) {
    throw internal_exception(
      "WINDOW_GHOST_SLICE ordered repository is missing finalized range position {}", pos);
  }
  return std::make_unique<window_ghost_slice_input>(std::move(batch), b);
}

std::unique_ptr<operator_data> sirius_physical_window_ghost_slice::execute(
  operator_data const& input_data, ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_window_ghost_slice::execute"};
  auto const& slice_in = dynamic_cast<window_ghost_slice_input const&>(input_data);
  auto const b         = slice_in.source_index();
  auto const descs     = _range_index->descriptors();
  if (!_source_plans || b >= _source_plans->size() || b >= descs.size()) {
    throw internal_exception("WINDOW_GHOST_SLICE source index {} is out of bounds", b);
  }

  auto const& idle_batches = slice_in.get_data_batches();
  if (idle_batches.size() != 1 || !idle_batches.front()) {
    throw internal_exception("WINDOW_GHOST_SLICE expects one primary input batch");
  }

  std::vector<std::shared_ptr<cucascade::data_batch>> out_batches{idle_batches.front()};
  std::vector<window_ghost_slice_output::destination> destinations{{b, b}};

  auto const& targets = (*_source_plans)[b];
  if (targets.empty()) {
    return std::make_unique<window_ghost_slice_output>(std::move(out_batches),
                                                       std::move(destinations));
  }

  auto ro_batches = slice_in.get_read_only_batches();
  auto& ro_batch  = ro_batches.front();
  // INVARIANT: all input batches arrive on target_space via
  // gpu_pipeline_task::execute -> pipelineable_operator_data::prepare_for_processing
  // -> lock_or_prepare_batch.
  // See docs/super-sirius/pipeline-execution.md "Per-task-device contract under SCHED-RR".
  auto& space = *ro_batch.get_memory_space();
  auto mr     = space.get_default_allocator();
  ro_batch.get_data()->cast<cucascade::gpu_table_representation>().wait_for_writer(stream);

  auto const raw_table = get_cudf_table_view(ro_batch);
  if (static_cast<std::size_t>(raw_table.num_columns()) != _prepared_types.size()) {
    throw std::invalid_argument("WINDOW_GHOST_SLICE input width does not match prepared schema");
  }

  auto const full_key_cols = window_key_spec{_plan.group_columns, _plan.order}.columns();
  std::vector<std::unique_ptr<cudf::column>> restored_keys;
  std::vector<cudf::column_view> search_cols(raw_table.begin(), raw_table.end());
  for (std::size_t i = 0; i < _active_layout.active_slots.size(); ++i) {
    if (!_active_layout.restore_active[i]) { continue; }
    auto const slot = _active_layout.active_slots[i];
    if (std::find(full_key_cols.begin(), full_key_cols.end(), slot) != full_key_cols.end()) {
      if (auto col = restore_prepared_key(
            search_cols[slot], *_active_layout.restore_active[i], stream, mr)) {
        search_cols[slot] = col->view();
        restored_keys.push_back(std::move(col));
      }
    }
  }
  cudf::table_view const search_table(search_cols);
  auto const active_source = search_table.select(_active_layout.active_slots);

  auto const materialize_active = [&](cudf::table_view view) {
    std::vector<std::unique_ptr<cudf::column>> cols;
    cols.reserve(_active_layout.active_slots.size());
    for (std::size_t i = 0; i < _active_layout.active_slots.size(); ++i) {
      auto const col_view = view.column(static_cast<cudf::size_type>(i));
      if (_active_layout.restore_active[i]) {
        if (auto widened =
              restore_prepared_key(col_view, *_active_layout.restore_active[i], stream, mr)) {
          cols.push_back(std::move(widened));
          continue;
        }
      }
      cols.push_back(std::make_unique<cudf::column>(col_view, stream, mr));
    }
    return std::make_unique<cudf::table>(std::move(cols));
  };

  for (auto const& target : targets) {
    auto const intervals =
      resolve_batch_slices_on_device(descs[b], target.requests, _plan, search_table, stream, mr);
    if (intervals.empty()) { continue; }

    std::unique_ptr<cudf::table> ghost_table;
    if (intervals.size() == 1) {
      auto const sub_view =
        cudf::slice(active_source, {intervals[0].first, intervals[0].second}, stream).front();
      ghost_table = materialize_active(sub_view);
    } else {
      std::vector<cudf::size_type> flat_bounds;
      flat_bounds.reserve(intervals.size() * 2);
      for (auto const& [lo, hi] : intervals) {
        flat_bounds.push_back(lo);
        flat_bounds.push_back(hi);
      }
      auto const sub_views = cudf::slice(active_source, flat_bounds, stream);
      auto concatenated    = cudf::concatenate(sub_views, stream, mr);
      auto cols            = concatenated->release();
      for (std::size_t i = 0; i < _active_layout.active_slots.size(); ++i) {
        if (!_active_layout.restore_active[i]) { continue; }
        if (auto widened = restore_prepared_key(
              cols[i]->view(), *_active_layout.restore_active[i], stream, mr)) {
          cols[i] = std::move(widened);
        }
      }
      ghost_table = std::make_unique<cudf::table>(std::move(cols));
    }

    out_batches.push_back(
      make_data_batch(std::move(ghost_table), space, stream, batch_telemetry()));
    destinations.push_back({target.target_primary, b});
  }

  ro_batch.record_reader_event(stream);
  return std::make_unique<window_ghost_slice_output>(std::move(out_batches),
                                                     std::move(destinations));
}

void sirius_physical_window_ghost_slice::sink(operator_data const& output_data, ::cuda::stream_ref)
{
  auto const& out     = dynamic_cast<window_ghost_slice_output const&>(output_data);
  auto const& batches = out.get_data_batches();
  auto const& dests   = out.destinations();
  if (batches.size() != dests.size()) {
    throw internal_exception("WINDOW_GHOST_SLICE output batches and destinations length mismatch");
  }
  for (std::size_t i = 0; i < batches.size(); ++i) {
    for (auto const& next : next_port_after_sink) {
      next.next_operator->push_data_batch_at_position(
        next.next_operator_port_name, batches[i], dests[i].position, dests[i].partition_idx);
    }
  }
}

}  // namespace sirius::op
