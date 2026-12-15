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

#include "op/sirius_physical_window_index.hpp"

#include "data/data_batch_utils.hpp"
#include "op/key_preparation.hpp"
#include "op/sirius_physical_window_endpoint.hpp"
#include "sirius/exception.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/utilities/error.hpp>

#include <array>
#include <stdexcept>
#include <utility>

namespace sirius::op {

sirius_physical_window_index::sirius_physical_window_index(
  duckdb::vector<logical_type> types,
  std::size_t estimated_cardinality,
  window_key_spec key_spec,
  std::vector<std::optional<cudf::data_type>> restore_key_types,
  std::shared_ptr<window_range_index> range_index,
  std::optional<framed_window_plan> carry_plan)
  : sirius_physical_operator(TYPE, std::move(types), estimated_cardinality),
    _key_spec(std::move(key_spec)),
    _key_columns(_key_spec.columns()),
    _restore_key_types(std::move(restore_key_types)),
    _range_index(std::move(range_index)),
    _carry_plan(std::move(carry_plan))
{
  if (!_range_index) {
    throw std::invalid_argument("[sirius_physical_window_index] range index must not be null");
  }
  if (_key_columns.empty()) {
    throw std::invalid_argument(
      "[sirius_physical_window_index] key_spec must have at least one key");
  }
  if (!_restore_key_types.empty() && _restore_key_types.size() != _key_columns.size()) {
    throw std::invalid_argument("[sirius_physical_window_index] restore_key_types length mismatch");
  }
  if (_carry_plan && _key_spec.group_count() != 0) {
    auto const frame = select_displaced_window_frame(*_carry_plan);
    _capture_range_extrema =
      frame && std::holds_alternative<framed_window_plan::range_endpoint>(frame->finite);
  }
}

std::unique_ptr<operator_data> sirius_physical_window_index::execute(
  operator_data const& input_data, ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_window_index::execute"};
  auto const& input   = dynamic_cast<pipelineable_operator_data const&>(input_data);
  auto const& batches = input.get_read_only_batches();
  if (batches.empty()) {
    return std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{});
  }
  if (batches.size() != 1 || !input.get_position().has_value()) {
    throw internal_exception(
      "WINDOW_INDEX expects one positioned range batch from MERGE_SORT (got {} batches)",
      batches.size());
  }

  auto const position = *input.get_position();
  auto const& batch   = batches.front();
  // INVARIANT: all input batches arrive on target_space via
  // gpu_pipeline_task::execute -> pipelineable_operator_data::prepare_for_processing
  // -> lock_or_prepare_batch (or MERGE_SORT running on the same task reservation).
  // See docs/super-sirius/pipeline-execution.md "Per-task-device contract under SCHED-RR".
  auto* space = batch.get_memory_space();
  if (!space || !batch.get_data()) {
    throw internal_exception("WINDOW_INDEX received a batch without memory space or data");
  }

  auto const table = get_cudf_table_view(batch);
  auto const rows  = table.num_rows();
  if (rows == 0) {
    return std::make_unique<pipelineable_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{});
  }

  auto mr = space->get_default_allocator();
  auto [first_key, last_key] =
    extract_endpoint_keys(table, _key_columns, 0, rows, stream, mr, _restore_key_types);

  window_range_descriptor descriptor{position,
                                     rows,
                                     batch.get_data()->get_size_in_bytes(),
                                     std::move(first_key),
                                     std::move(last_key)};
  if (_carry_plan) {
    descriptor.boundary_states =
      summarize_window_boundaries(*_carry_plan, descriptor, table, stream, mr);
  }
  auto const& edges = descriptor.boundary_states;
  if (_capture_range_extrema && edges.first_group_end != rows) {
    std::array<cudf::size_type, 2> const positions{edges.first_group_end - 1,
                                                   edges.last_group_begin};
    auto map = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                         positions.size(),
                                         cudf::mask_state::UNALLOCATED,
                                         stream,
                                         mr);
    CUDF_CUDA_TRY(cudaMemcpyAsync(map->mutable_view().data<cudf::size_type>(),
                                  positions.data(),
                                  sizeof(positions),
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    auto keys  = cudf::gather(cudf::table_view{{table.column(_key_columns.back())}},
                             map->view(),
                             cudf::out_of_bounds_policy::DONT_CHECK,
                             stream,
                             mr);
    auto order = keys->view().column(0);
    std::unique_ptr<cudf::column> restored;
    if (!_restore_key_types.empty() && _restore_key_types.back()) {
      restored = restore_prepared_key(order, *_restore_key_types.back(), stream, mr);
      if (restored) { order = restored->view(); }
    }
    descriptor.inner_order_keys.emplace(extract_key_cell(order, 0, stream, mr),
                                        extract_key_cell(order, 1, stream, mr));
  }
  _range_index->record(std::move(descriptor));

  return std::make_unique<pipelineable_operator_data>(input.get_data_batches(), position);
}

}  // namespace sirius::op
