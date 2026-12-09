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
#include "sirius/exception.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/utilities/error.hpp>

#include <stdexcept>
#include <utility>

namespace sirius::op {

sirius_physical_window_index::sirius_physical_window_index(
  duckdb::vector<logical_type> types,
  std::size_t estimated_cardinality,
  window_key_spec key_spec,
  std::vector<std::optional<cudf::data_type>> restore_key_types,
  std::shared_ptr<window_range_index> range_index)
  : sirius_physical_operator(TYPE, std::move(types), estimated_cardinality),
    _key_spec(std::move(key_spec)),
    _key_columns(_key_spec.columns()),
    _restore_key_types(std::move(restore_key_types)),
    _range_index(std::move(range_index))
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
  // Gather the two boundary rows first, then widen any key column that requires its logical type
  // (e.g. a RANGE offset's order key) on the 2-row table only.
  std::vector<cudf::column_view> selected;
  selected.reserve(_key_columns.size());
  for (auto const col : _key_columns) {
    selected.push_back(table.column(col));
  }
  cudf::table_view const keys_view(selected);

  std::int32_t const host_indices[2] = {0, rows - 1};
  auto indices                       = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, 2, cudf::mask_state::UNALLOCATED, stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(indices->mutable_view().data<std::int32_t>(),
                                host_indices,
                                sizeof(host_indices),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  auto gathered =
    cudf::gather(keys_view, indices->view(), cudf::out_of_bounds_policy::DONT_CHECK, stream, mr);

  auto const gathered_view = gathered->view();
  std::vector<std::unique_ptr<cudf::column>> restored_cols;
  std::vector<cudf::column_view> endpoint_views(gathered_view.begin(), gathered_view.end());
  for (std::size_t i = 0; i < _restore_key_types.size(); ++i) {
    if (!_restore_key_types[i]) { continue; }
    if (auto col = restore_prepared_key(endpoint_views[i], *_restore_key_types[i], stream, mr)) {
      endpoint_views[i] = col->view();
      restored_cols.push_back(std::move(col));
    }
  }

  std::vector<cudf::size_type> all_endpoint_cols(endpoint_views.size());
  for (std::size_t i = 0; i < endpoint_views.size(); ++i) {
    all_endpoint_cols[i] = static_cast<cudf::size_type>(i);
  }
  auto [first_key, last_key] =
    extract_endpoint_keys(cudf::table_view(endpoint_views), all_endpoint_cols, 0, 2, stream, mr);

  _range_index->record({position,
                        rows,
                        batch.get_data()->get_size_in_bytes(),
                        std::move(first_key),
                        std::move(last_key)});

  return std::make_unique<pipelineable_operator_data>(input.get_data_batches(), position);
}

}  // namespace sirius::op
