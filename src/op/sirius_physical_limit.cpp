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

#include "op/sirius_physical_limit.hpp"

#include "data/data_batch_utils.hpp"
#include "sirius/exception.hpp"
#include "telemetry/nvtx.hpp"

#include <cudf/copying.hpp>

#include <rmm/cuda_device.hpp>

#include <cucascade/cudf/gpu_data_representation.hpp>

#include <deque>

namespace sirius {
namespace op {

namespace {
// A discarded input never reaches GPU task preparation. Release GPU-resident inputs on their
// owning device, matching other task-creation paths that discard repository batches.
void release_unused_batch(std::shared_ptr<cucascade::data_batch>& batch)
{
  if (!batch) { return; }
  std::optional<rmm::cuda_set_device_raii> device_guard;
  {
    auto ro     = batch->to_read_only();
    auto* space = ro.get_memory_space();
    if (space && space->get_tier() == cucascade::memory::Tier::GPU) {
      device_guard.emplace(rmm::cuda_device_id{space->get_device_id()});
    }
  }
  batch.reset();
}

std::unique_ptr<operator_data> execute_slice(const pipelineable_operator_data& input,
                                             std::size_t slice_begin,
                                             std::size_t slice_count,
                                             std::optional<std::size_t> position,
                                             sirius_physical_operator& op,
                                             ::cuda::stream_ref stream)
{
  auto batches = input.get_read_only_batches();
  if (batches.size() != 1) { throw internal_exception("Limit task requires one input batch"); }
  auto const& batch = batches.front();
  auto view         = sirius::get_cudf_table_view(batch);
  if (slice_begin > static_cast<std::size_t>(view.num_rows()) ||
      slice_count > static_cast<std::size_t>(view.num_rows()) - slice_begin) {
    throw internal_exception("Limit slice exceeds input rows");
  }
  if (slice_begin == 0 && slice_count == static_cast<std::size_t>(view.num_rows())) {
    // The next inline operator runs without another preparation step. Keep the prepared readers
    // alive across input replacement, including against spill requests selected before this task.
    return input.forward_with_read_only_locks(position);
  }
  auto slices = cudf::slice(view,
                            {static_cast<cudf::size_type>(slice_begin),
                             static_cast<cudf::size_type>(slice_begin + slice_count)},
                            stream);
  auto table  = std::make_unique<cudf::table>(
    slices.front(),
    stream,
    cudf::memory_resources{batch.get_memory_space()->get_default_allocator(),
                           batch.get_memory_space()->get_default_allocator()});
  auto output = sirius::make_data_batch(
    std::move(table), *batch.get_memory_space(), stream, op.batch_telemetry());
  return std::make_unique<pipelineable_operator_data>(std::vector{std::move(output)}, position);
}
}  // namespace

sirius_physical_unordered_streaming_limit::sirius_physical_unordered_streaming_limit(
  duckdb::vector<sirius::logical_type> types,
  duckdb::BoundLimitNode limit_val_p,
  duckdb::BoundLimitNode offset_val_p,
  std::size_t estimated_cardinality,
  bool parallel)
  : sirius_physical_operator(TYPE, std::move(types), estimated_cardinality),
    limit_val(std::move(limit_val_p)),
    offset_val(std::move(offset_val_p)),
    parallel(parallel),
    _remaining_offset(offset_val.Type() == duckdb::LimitNodeType::CONSTANT_VALUE
                        ? offset_val.GetConstantValue()
                        : 0),
    _remaining_limit(
      limit_val.Type() == duckdb::LimitNodeType::CONSTANT_VALUE ? limit_val.GetConstantValue() : 0)
{
}

sirius_physical_unordered_streaming_limit::claim_request::claim_request(
  sirius_physical_unordered_streaming_limit& owner, std::size_t rows)
  : _owner(owner)
{
  std::lock_guard<std::mutex> guard(_owner._claim_mutex);
  _skip = std::min(_owner._remaining_offset, rows);
  _take = std::min(_owner._remaining_limit, rows - _skip);
  _owner._remaining_offset -= _skip;
  _owner._remaining_limit -= _take;
  if (_skip != 0 || _take != 0) { ++_owner._pending_quota_claims; }
}

sirius_physical_unordered_streaming_limit::claim_request::~claim_request() noexcept
{
  if (_approved) { return; }
  std::lock_guard<std::mutex> guard(_owner._claim_mutex);
  // Other tasks may have committed in the meantime: never restore a counter snapshot.
  _owner._remaining_offset += _skip;
  _owner._remaining_limit += _take;
  if (_skip != 0 || _take != 0) { --_owner._pending_quota_claims; }
  _owner.update_exhaustion();
}

void sirius_physical_unordered_streaming_limit::claim_request::approve() noexcept
{
  if (_approved) { return; }
  std::lock_guard<std::mutex> guard(_owner._claim_mutex);
  _approved                  = true;
  _owner._has_approved_claim = true;
  if (_skip != 0 || _take != 0) { --_owner._pending_quota_claims; }
  _owner.update_exhaustion();
}

void sirius_physical_unordered_streaming_limit::update_exhaustion()
{
  // Only reservations that could refund offset/limit rows delay exhaustion. Zero-row requests
  // may overlap indefinitely on an open stream, but already-created tasks still drain normally.
  // LIMIT 0 needs a successful empty output before stopping for downstream aggregates.
  if (_has_approved_claim && _remaining_limit == 0 && _pending_quota_claims == 0) {
    _limit_exhausted.store(true, std::memory_order_release);
  }
}

std::unique_ptr<operator_data> sirius_physical_unordered_streaming_limit::execute(
  const operator_data& input_data, ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_unordered_streaming_limit::execute"};
  if (limit_val.Type() != duckdb::LimitNodeType::CONSTANT_VALUE ||
      (offset_val.Type() != duckdb::LimitNodeType::CONSTANT_VALUE &&
       offset_val.Type() != duckdb::LimitNodeType::UNSET)) {
    throw not_implemented_exception("Streaming limit requires constant limit/offset");
  }
  auto const& input   = dynamic_cast<const pipelineable_operator_data&>(input_data);
  auto const& batches = input.get_data_batches();
  if (batches.size() > 1) { return execute_batches(input, stream); }
  if (batches.size() != 1) { throw internal_exception("Limit task requires one input batch"); }
  auto rows = sirius::get_batch_rows_and_bytes(*batches.front()).rows;
  if (!rows) { throw internal_exception("Cannot determine batch row count for unordered LIMIT"); }
  claim_request claim(*this, *rows);
  auto output =
    execute_slice(input, claim.slice_begin(), claim.slice_count(), std::nullopt, *this, stream);
  // Finish GPU work and all output allocations before committing. The executor's remaining
  // diagnostics do not perform retryable GPU allocations; extending its retry boundary must
  // preserve this contract. Returning the completed unique_ptr cannot throw.
  stream.sync();
  claim.approve();
  return output;
}

std::unique_ptr<operator_data> sirius_physical_unordered_streaming_limit::execute_batches(
  const pipelineable_operator_data& input, ::cuda::stream_ref stream)
{
  // An operator ahead of this one in the pipeline can emit several batches per task (a hash join
  // gathers a large output in slices). Each batch claims its own rows; a batch claimed whole is
  // forwarded, and only a partly claimed one is copied.
  std::deque<claim_request> claims;
  std::vector<std::shared_ptr<cucascade::data_batch>> outputs;
  auto const& batches = input.get_read_only_batches();
  for (std::size_t i = 0; i < batches.size(); ++i) {
    auto const& batch = batches[i];
    auto const view   = sirius::get_cudf_table_view(batch);
    auto const& claim = claims.emplace_back(*this, static_cast<std::size_t>(view.num_rows()));
    bool const last   = i + 1 == batches.size();
    // The same 0-row output as a single-batch task that claims nothing.
    if (claim.slice_count() == 0 && (!outputs.empty() || !last)) { continue; }
    if (claim.slice_count() == static_cast<std::size_t>(view.num_rows())) {
      outputs.push_back(input.get_data_batches()[i]);
      continue;
    }
    auto const begin = static_cast<cudf::size_type>(claim.slice_begin());
    auto const end   = static_cast<cudf::size_type>(claim.slice_begin() + claim.slice_count());
    auto slices      = cudf::slice(view, {begin, end}, stream);
    auto table       = std::make_unique<cudf::table>(
      slices.front(),
      stream,
      cudf::memory_resources{batch.get_memory_space()->get_default_allocator(),
                             batch.get_memory_space()->get_default_allocator()});
    outputs.push_back(sirius::make_data_batch(
      std::move(table), *batch.get_memory_space(), stream, batch_telemetry()));
  }
  // Committed only once every output is complete, as in execute().
  stream.sync();
  for (auto& claim : claims) {
    claim.approve();
  }
  // The next inline operator runs without another preparation step, as in execute_slice.
  return input.forward_with_read_only_locks(std::move(outputs), std::nullopt);
}

sirius_physical_streaming_limit::sirius_physical_streaming_limit(
  duckdb::vector<sirius::logical_type> types,
  duckdb::BoundLimitNode limit_val_p,
  duckdb::BoundLimitNode offset_val_p,
  std::size_t estimated_cardinality,
  bool parallel)
  : sirius_physical_operator(
      SiriusPhysicalOperatorType::STREAMING_LIMIT, std::move(types), estimated_cardinality),
    limit_val(std::move(limit_val_p)),
    offset_val(std::move(offset_val_p)),
    parallel(parallel),
    _remaining_offset(0),
    _remaining_limit(0)
{
  if (limit_val.Type() == duckdb::LimitNodeType::CONSTANT_VALUE) {
    _remaining_limit = limit_val.GetConstantValue();
  }
  if (offset_val.Type() == duckdb::LimitNodeType::CONSTANT_VALUE) {
    _remaining_offset = offset_val.GetConstantValue();
  }
}

std::unique_ptr<operator_data> sirius_physical_streaming_limit::get_next_task_input_data()
{
  std::lock_guard<std::mutex> guard(_claim_mutex);
  if (!is_source_pipeline_finished()) {
    throw internal_exception("STREAMING_LIMIT requires a completed producer");
  }
  if (limit_val.Type() != duckdb::LimitNodeType::CONSTANT_VALUE ||
      (offset_val.Type() != duckdb::LimitNodeType::CONSTANT_VALUE &&
       offset_val.Type() != duckdb::LimitNodeType::UNSET)) {
    throw not_implemented_exception("Streaming limit requires constant limit/offset");
  }
  auto* repo = get_port("default")->repo;
  if (!_positions && repo->get_ordering() == cucascade::data_repository_ordering::ORDERED) {
    _positions = repo->get_positions();
  }
  // Retain at most one candidate for the required empty output if no task selects any rows.
  std::shared_ptr<cucascade::data_batch> empty_batch;
  std::optional<std::size_t> empty_position;
  std::size_t empty_begin = 0;
  while (true) {
    std::shared_ptr<cucascade::data_batch> batch;
    std::optional<std::size_t> position;
    if (_positions) {
      if (_next_position == _positions->size()) { break; }
      position = (*_positions)[_next_position];
      batch    = repo->pop_data_batch_by_position(*position);
      if (!batch) { throw internal_exception("STREAMING_LIMIT input position disappeared"); }
      ++_next_position;
    } else {
      batch = repo->pop_next_data_batch();
      if (!batch) { break; }
    }
    if (_remaining_limit == 0 && (_has_output_task || empty_batch)) {
      // No GPU task or row metadata is needed for trailing input that cannot contribute rows.
      release_unused_batch(batch);
      continue;
    }
    auto rows = sirius::get_batch_rows_and_bytes(*batch).rows;
    if (!rows) { throw internal_exception("Cannot determine batch row count for STREAMING_LIMIT"); }
    auto skip = std::min(_remaining_offset, *rows);
    auto take = std::min(_remaining_limit, *rows - skip);
    _remaining_offset -= skip;
    _remaining_limit -= take;
    if (take == 0) {
      if (!_has_output_task && !empty_batch) {
        empty_batch    = std::move(batch);
        empty_position = position;
        empty_begin    = skip;
      } else {
        release_unused_batch(batch);
      }
      continue;
    }
    release_unused_batch(empty_batch);
    _has_output_task = true;
    return std::make_unique<limiting_operator_data>(
      std::vector{std::move(batch)}, skip, take, position);
  }
  if (!empty_batch) { return nullptr; }
  _has_output_task = true;
  return std::make_unique<limiting_operator_data>(
    std::vector{std::move(empty_batch)}, empty_begin, 0, empty_position);
}

std::unique_ptr<operator_data> sirius_physical_streaming_limit::execute(
  const operator_data& input_data, ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_streaming_limit::execute"};
  auto const& input = dynamic_cast<const limiting_operator_data&>(input_data);
  return execute_slice(
    input, input.slice_begin, input.slice_count, input.get_position(), *this, stream);
}

}  // namespace op
}  // namespace sirius
