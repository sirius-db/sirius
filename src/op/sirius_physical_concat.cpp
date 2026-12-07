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

#include "op/sirius_physical_concat.hpp"

#include "cuda/device_health.hpp"
#include "data/data_batch_utils.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "op/merge/gpu_merge_impl.hpp"
#include "pipeline/sirius_pipeline.hpp"  // IWYU pragma: keep
#include "telemetry/nvtx.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/aligned.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <limits>
#include <new>

namespace sirius {
namespace op {
namespace {

using batch_ptr = std::shared_ptr<cucascade::data_batch>;
using columns   = std::vector<std::unique_ptr<cudf::column>>;
using cucascade::gpu_table_representation;
using cucascade::memory::memory_space;
using memory_manager = memory::sirius_memory_reservation_manager;

struct concat_column {
  cudf::data_type type;
  std::size_t element_bytes;
};

struct concat_layout {
  memory_space const* space = nullptr;
  cudf::size_type rows      = 0;
  std::vector<cudf::size_type> source_rows;
  std::vector<concat_column> columns;
};

std::size_t aligned_column_bytes(cudf::size_type rows, concat_column const& column)
{ return rmm::align_up(rows * column.element_bytes, rmm::CUDA_ALLOCATION_ALIGNMENT); }

/// One task's checkpoint. The original batch slots carry the unconsumed suffixes.
/// Once there is progress to retry, the last slot holds all completed output columns.
class column_concat_input final : public partitioned_operator_data {
 public:
  column_concat_input(std::vector<batch_ptr> batches,
                      std::size_t partition_idx,
                      partition_placement const& placement,
                      concat_layout layout)
    : partitioned_operator_data(std::move(batches), partition_idx, placement),
      _layout(std::move(layout))
  { set_preferred_device_id(_layout.space->get_device_id()); }

  bool exclude_from_memory_history() const noexcept override { return true; }
  bool allow_compressed_spill() const noexcept override { return false; }

  std::optional<std::size_t> processing_peak_memory_estimate(
    memory_space const* target_space) const override
  {
    if (!matches_target(target_space)) { return std::nullopt; }
    // Every column performs one destination allocation. Each source buffer uses the same tracker
    // and the sum of its aligned frees is at least the destination's aligned allocation.
    // Completed output is already in the task's batches, including on a spill/reload.
    std::size_t peak = 0;
    for (auto c = _next_column; c < _layout.columns.size(); ++c) {
      peak = std::max(peak, aligned_column_bytes(_layout.rows, _layout.columns[c]));
    }
    return peak;
  }

  std::optional<std::size_t> materialization_memory_estimate(
    memory_space const* target_space) const override;

  void prepare_for_processing(memory_space const* target_space, ::cuda::stream_ref stream) override
  {
    _progressive = matches_target(target_space);
    if (!_progressive && _next_column != 0) {
      throw std::logic_error("CONCAT checkpoint must resume in its original GPU memory space");
    }
    partitioned_operator_data::prepare_for_processing(target_space ? target_space : _layout.space,
                                                      stream);
  }

  bool progressive() const noexcept { return _progressive; }

  batch_ptr concatenate(::cuda::stream_ref stream,
                        telemetry::batch_telemetry_info const& telemetry) const;

 private:
  bool matches_target(memory_space const* target_space) const noexcept
  { return target_space == nullptr || target_space == _layout.space; }

  concat_layout _layout;
  mutable std::size_t _next_column = 0;
  bool _progressive                = false;
};

std::optional<std::size_t> column_concat_input::materialization_memory_estimate(
  memory_space const* target_space) const
{
  if (!matches_target(target_space)) { return std::nullopt; }
  auto const& batches = get_data_batches();
  std::size_t bytes   = 0;
  for (std::size_t b = 0; b < batches.size(); ++b) {
    auto const ro = batches[b]->to_read_only();
    if (ro.get_memory_space() == _layout.space) { continue; }
    // Queued downgrade uses the raw HOST/DISK layouts. The converters allocate one buffer per
    // column, irrespective of the packing/alignment of the offsets in the spilled representation.
    bool const prefix = b == _layout.source_rows.size();
    auto const rows   = prefix ? _layout.rows : _layout.source_rows[b];
    auto const first  = prefix ? 0 : _next_column;
    auto const last   = prefix ? _next_column : _layout.columns.size();
    for (auto c = first; c < last; ++c) {
      bytes = memory::saturating_add(bytes, aligned_column_bytes(rows, _layout.columns[c]));
    }
  }
  return bytes;
}

// No destination null mask or cuDF scratch allocation is needed on this path.
bool supported_column(cudf::column_view const& column)
{
  return cudf::is_fixed_width(column.type()) && !column.nullable() && column.offset() == 0 &&
         column.num_children() == 0;
}

bool supported_space(memory_space const& space)
{
  if (memory_manager::gpu_allocation_tracking_scope(space) !=
      memory_manager::allocation_tracking_scope::PER_THREAD) {
    return false;
  }
  auto const* allocator = space.get_memory_resource_of<cucascade::memory::Tier::GPU>();
  auto upstream         = allocator->get_upstream_resource();
  return ::cuda::mr::resource_cast<rmm::mr::cuda_async_memory_resource>(&upstream) != nullptr;
}

// Inspection never submits CUDA work or changes the batch's representation or writer event.
std::optional<concat_layout> inspect_owned_concat_inputs(std::vector<batch_ptr> const& batches,
                                                         std::optional<int> partition_device)
{
  concat_layout layout;
  layout.source_rows.reserve(batches.size());
  constexpr auto row_limit = static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max());
  for (auto const& batch : batches) {
    if (batch.use_count() != 1 || batch->get_subscriber_count() != 0) { return std::nullopt; }
    auto owner = batch->try_to_read_only();
    if (!owner || batch.use_count() != 2 || !has_tracked_partition_buffers(*batch)) {
      return std::nullopt;
    }
    auto const* gpu = dynamic_cast<gpu_table_representation const*>(owner->get_data());
    if (!gpu || !gpu->owns_table() || gpu->get_writer_event() == nullptr) { return std::nullopt; }
    auto const* current_space = owner->get_memory_space();
    if ((layout.space && current_space != layout.space) ||
        (partition_device && current_space->get_device_id() != *partition_device)) {
      return std::nullopt;
    }

    auto const view = gpu->get_table_view();
    if (view.num_columns() == 0 || view.num_rows() == 0 ||
        static_cast<std::size_t>(view.num_rows()) > row_limit - layout.rows) {
      return std::nullopt;
    }
    if (layout.source_rows.empty()) {
      if (!supported_space(*current_space)) { return std::nullopt; }
      layout.space = current_space;
      layout.columns.reserve(view.num_columns());
      for (auto const& column : view) {
        if (!supported_column(column)) { return std::nullopt; }
        layout.columns.push_back({column.type(), cudf::size_of(column.type())});
      }
    } else {
      if (view.num_columns() != static_cast<cudf::size_type>(layout.columns.size())) {
        return std::nullopt;
      }
      for (cudf::size_type c = 0; c < view.num_columns(); ++c) {
        auto const column = view.column(c);
        if (!supported_column(column) || column.type() != layout.columns[c].type) {
          return std::nullopt;
        }
      }
    }
    layout.rows += view.num_rows();
    layout.source_rows.push_back(view.num_rows());
  }

  return layout;
}

void check_concat_cuda(cudaError_t status)
{
  check_cuda_health(status);
  CUDF_CUDA_TRY(status);
}

// Allocate the representation, owning table and writer event while all inputs are still intact.
// The table shell is filled only after a checked stream join, so the earlier event is sufficient
// when the representation becomes visible to another worker.
struct concat_checkpoint_table {
  concat_checkpoint_table(memory_space& space, ::cuda::stream_ref stream)
  {
    auto owned     = std::make_unique<cudf::table>();
    table          = owned.get();
    representation = gpu_table_representation::make_written_on(std::move(owned), space, stream);
  }

  void install(cucascade::mutable_data_batch& owner, columns data)
  {
    // The vector already owns every validated, equal-length column. cuDF's owning-table
    // constructor takes the vector's storage, and the move into the preallocated shell is noexcept.
    cudf::table complete(std::move(data));
    std::destroy_at(table);
    std::construct_at(table, std::move(complete));
    owner.set_data(std::move(representation));
  }

  cudf::table* table;
  std::unique_ptr<gpu_table_representation> representation;
};

batch_ptr column_concat_input::concatenate(::cuda::stream_ref stream,
                                           telemetry::batch_telemetry_info const& telemetry) const
{
  // GPU preparation held read locks. These wrappers were claimed exclusively before the
  // first attempt. A queued retry can be downgraded, but the executor and queued-task
  // downgrade path take exclusive ownership of the task while touching its wrappers.
  remove_read_only_lock();
  auto const& batches = get_data_batches();
  std::vector<cucascade::mutable_data_batch> owners;
  owners.reserve(batches.size());
  for (auto const& batch : batches) {
    owners.push_back(batch->to_mutable());
  }

  // INVARIANT: gpu_pipeline_task::execute prepares all the batches on its reservation space.
  auto& space             = *owners.front().get_memory_space();
  auto const allocator    = space.get_default_allocator();
  auto const start        = _next_column;
  auto const column_count = _layout.columns.size();
  auto const source_count = _layout.source_rows.size();
  std::vector<columns> sources;
  sources.reserve(source_count);
  columns output;
  output.reserve(column_count);

  // Stage all resources that may fail before releasing any table. The first retry slot is
  // installed only after reaching a useful checkpoint.
  std::vector<concat_checkpoint_table> suffix_checkpoints;
  suffix_checkpoints.reserve(source_count);
  for (std::size_t b = 0; b < source_count; ++b) {
    suffix_checkpoints.emplace_back(space, stream);
  }
  concat_checkpoint_table prefix_checkpoint(space, stream);
  batch_ptr prefix_batch;
  if (start == 0) {
    reserve_retry_batch();
    auto empty = std::make_unique<gpu_table_representation>(
      std::make_unique<cudf::table>(), space, ::cuda::stream_ref{cudaStream_t{nullptr}});
    auto const id = get_next_batch_id();
    prefix_batch  = cucascade::data_batch::make(
      id, std::move(empty), telemetry::quent_data_batch_probe::create(telemetry, id));
    owners.push_back(prefix_batch->to_mutable());
  } else {
    prefix_batch = batches.back();
  }

  for (std::size_t b = 0; b < source_count; ++b) {
    auto& gpu = owners[b].get_data()->cast<gpu_table_representation>();
    sources.push_back(gpu.release_table(stream)->release());
  }
  if (start != 0) {
    auto& gpu   = owners.back().get_data()->cast<gpu_table_representation>();
    auto prefix = gpu.release_table(stream)->release();
    std::move(prefix.begin(), prefix.end(), std::back_inserter(output));
  }

  for (; _next_column < column_count; ++_next_column) {
    auto const current = _next_column - start;
    auto const spec    = _layout.columns[_next_column];
    std::unique_ptr<cudf::column> column;
    try {
      column = cudf::make_fixed_width_column(
        spec.type, _layout.rows, cudf::mask_state::UNALLOCATED, stream, allocator);
    } catch (rmm::out_of_memory const&) {
      // A failed join must escape as a device failure, never queue an unsafe checkpoint.
      check_concat_cuda(cudaStreamSynchronize(stream.get()));
      for (std::size_t b = 0; b < source_count; ++b) {
        auto& source = sources[b];
        source.erase(source.begin(), source.begin() + current);
        suffix_checkpoints[b].install(owners[b], std::move(source));
      }
      if (_next_column != 0) {
        prefix_checkpoint.install(owners.back(), std::move(output));
        if (start == 0) { append_retry_batch(std::move(prefix_batch)); }
      }
      throw;
    }
    auto* destination = static_cast<std::byte*>(column->mutable_view().head<void>());
    for (auto const& source : sources) {
      auto const view  = source[current]->view();
      auto const bytes = view.size() * spec.element_bytes;
      check_concat_cuda(
        cudaMemcpyAsync(destination, view.head(), bytes, cudaMemcpyDeviceToDevice, stream.get()));
      destination += bytes;
    }
    output.push_back(std::move(column));

    // The CUDA async pool orders these frees after the copies on the same stream. Submission
    // credits the same reservation tracker that will account for the next allocation.
    for (auto& source : sources) {
      source[current].reset();
    }
  }

  check_concat_cuda(cudaStreamSynchronize(stream.get()));
  for (std::size_t b = 0; b < source_count; ++b) {
    suffix_checkpoints[b].install(owners[b], {});
  }
  prefix_checkpoint.install(owners.back(), std::move(output));
  return prefix_batch;
}

}  // namespace

sirius_physical_concat::sirius_physical_concat(duckdb::vector<sirius::logical_type> types,
                                               std::size_t estimated_cardinality,
                                               bool concat_all,
                                               uint64_t concat_batch_bytes)
  : sirius_physical_partition_consumer_operator(
      SiriusPhysicalOperatorType::CONCAT, std::move(types), estimated_cardinality)
{
  _concat_all         = concat_all;
  _concat_batch_bytes = concat_batch_bytes;
}

std::optional<std::vector<uint64_t>> sirius_physical_concat::plan_pull_for_partition(
  ::cucascade::shared_data_repository& repo,
  std::size_t partition_idx,
  bool pipeline_finished) const
{
  auto batch_ids = repo.get_batch_ids(partition_idx);
  if (batch_ids.empty()) { return std::nullopt; }

  // A concat-all group is the whole partition, so it can only form once the source is done.
  if (_concat_all && !pipeline_finished) { return std::nullopt; }

  std::vector<uint64_t> group;
  std::size_t total_batch_size = 0;
  std::size_t total_rows       = 0;
  constexpr auto row_limit = static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max());
  for (auto const batch_id : batch_ids) {
    auto batch_idle  = repo.get_data_batch_by_id(batch_id, partition_idx);
    auto const stats = get_batch_rows_and_bytes(*batch_idle);
    if (stats.rows.has_value()) {
      if (*stats.rows > row_limit - total_rows) {
        if (!_concat_all && !group.empty()) { return group; }
        throw std::overflow_error("CONCAT partition exceeds the cuDF row-count limit");
      }
      total_rows += *stats.rows;
    }
    // Unknown row counts are checked against the actual tables after preparation. The byte count
    // is the decoded size: a compressed batch occupies a fraction of what the task will decode.
    total_batch_size = memory::saturating_add(total_batch_size, stats.bytes);
    if (!_concat_all && total_batch_size > _concat_batch_bytes) {
      // The accumulated group is complete; the overflowing batch seeds the next group.
      if (!group.empty()) { return group; }
      // The first batch alone exceeds the threshold. Release it as a single-batch group unless
      // it is the only batch and more data may still arrive.
      if (pipeline_finished || batch_ids.size() > 1) { return std::vector<uint64_t>{batch_id}; }
      return std::nullopt;
    }
    group.push_back(batch_id);
  }

  // The whole partition fits under the threshold: keep accumulating until the source is done.
  if (!pipeline_finished) { return std::nullopt; }
  return group;
}

std::optional<task_creation_hint> sirius_physical_concat::get_next_task_hint()
{
  std::lock_guard<std::mutex> lg(lock);

  if (ports.size() != 1) {
    throw std::runtime_error("sirius_physical_concat: there should be only one port");
  }

  auto const port_ptr          = ports.begin()->second;
  bool const pipeline_finished = is_source_pipeline_finished();

  // If the source pipeline is done, we're ready to process whatever data remains
  if (pipeline_finished) {
    if (port_ptr->repo->total_size() > 0) {
      return task_creation_hint{TaskCreationHint::READY, this};
    }
    return std::nullopt;
  }

  if (_concat_all) {
    // if we need to concat all then we need to wait for the pipeline to be finished
    return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA,
                              &(port_ptr->src_pipeline->get_operators()[0].get())};
  }

  // Source pipeline still running — fire early only if some partition already holds a group
  // that get_next_task_input_data would release.
  for (std::size_t i = 0; i < port_ptr->repo->num_partitions(); i++) {
    if (plan_pull_for_partition(*port_ptr->repo, i, /*pipeline_finished=*/false)) {
      return task_creation_hint{TaskCreationHint::READY, this};
    }
  }

  // Not enough data yet — wait for more from the source pipeline
  return task_creation_hint{TaskCreationHint::WAITING_FOR_INPUT_DATA,
                            &(port_ptr->src_pipeline->get_operators()[0].get())};
}

std::unique_ptr<operator_data> sirius_physical_concat::get_next_task_input_data()
{
  std::unique_lock<std::mutex> lg(lock);

  // assert that there is only one port
  if (ports.size() != 1) {
    throw std::runtime_error("sirius_physical_concat: there should be only one port");
  }

  auto const port_ptr          = ports.begin()->second;
  bool const pipeline_finished = is_source_pipeline_finished();
  auto const pipeline          = get_pipeline();
  bool const standalone =
    !pipeline || (pipeline->get_source().get() == this && pipeline->get_sink().get() == this);

  // Pull from the first partition where the group-forming policy releases a group.
  for (std::size_t i = 0; i < port_ptr->repo->num_partitions(); i++) {
    auto plan = plan_pull_for_partition(*port_ptr->repo, i, pipeline_finished);
    if (!plan) { continue; }
    auto const placement = this->placement();
    std::vector<std::shared_ptr<::cucascade::data_batch>> input_batch;
    input_batch.reserve(plan->size());
    if (_unsunk_groups.size() <= i) { _unsunk_groups.resize(i + 1, 0); }
    _input_claimed = true;
    for (auto const batch_id : *plan) {
      input_batch.push_back(port_ptr->repo->pop_data_batch_by_id(batch_id, i));
    }
    ++_unsunk_groups[i];
    lg.unlock();

    if (standalone && input_batch.size() > 1 && port_directive().empty()) {
      try {
        if (auto layout = inspect_owned_concat_inputs(input_batch, placement->device_for(i))) {
          return std::make_unique<column_concat_input>(
            std::move(input_batch), i, *placement, std::move(*layout));
        }
      } catch (std::bad_alloc const&) {
        // Admission only reads the batches. Optional metadata or payload allocation failure
        // leaves the original owners available for the eager task.
      }
    }
    // Preserve the existing partition placement for the downstream consumer.
    return std::make_unique<partitioned_operator_data>(std::move(input_batch), i, *placement);
  }
  return nullptr;
}

std::unique_ptr<operator_data> sirius_physical_concat::execute(const operator_data& input_data,
                                                               ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_concat::execute"};
  auto partitioned_input_data = dynamic_cast<const partitioned_operator_data*>(&input_data);
  if (partitioned_input_data == nullptr) {
    throw std::runtime_error(
      "sirius_physical_concat: input_data is not a partitioned_operator_data");
  }
  // CONCAT coalesces one partition at a time, so its input is always indexed; unindexed data
  // would silently collapse every partition into slot 0.
  auto const partition_idx_opt = partitioned_input_data->get_partition_idx();
  if (!partition_idx_opt.has_value()) {
    throw std::runtime_error("sirius_physical_concat: input_data carries no partition index");
  }
  auto partition_idx   = *partition_idx_opt;
  auto const placement = this->placement();
  if (auto const* owned = dynamic_cast<column_concat_input const*>(&input_data);
      owned && owned->progressive()) {
    std::vector<batch_ptr> output_batches;
    output_batches.reserve(1);
    output_batches.push_back(owned->concatenate(stream, batch_telemetry()));
    return std::make_unique<partitioned_operator_data>(
      std::move(output_batches), partition_idx, *placement);
  }
  const auto& input_batches = partitioned_input_data->get_read_only_batches();
  if (input_batches.empty()) {
    return std::make_unique<partitioned_operator_data>(
      std::vector<std::shared_ptr<cucascade::data_batch>>{}, partition_idx, *placement);
  }

  cucascade::memory::memory_space* space = input_batches[0].get_memory_space();
  if (space == nullptr) { throw std::runtime_error("sirius_physical_concat: space is nullptr"); }
  // Validate the actual GPU tables even when callers supply plain partitioned_operator_data
  // or a representation had no row-count metadata during group selection.
  constexpr auto row_limit = static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max());
  std::size_t rows         = 0;
  for (auto const& batch : input_batches) {
    if (batch.get_memory_space() != space) {
      throw std::runtime_error("CONCAT input was not prepared on one memory space");
    }
    auto const batch_rows = static_cast<std::size_t>(get_cudf_table_view(batch).num_rows());
    if (batch_rows > row_limit - rows) {
      throw std::overflow_error("CONCAT partition exceeds the cuDF row-count limit");
    }
    rows += batch_rows;
  }
  std::vector<std::shared_ptr<cucascade::data_batch>> output_batches;
  output_batches.reserve(1);
  if (input_batches.size() == 1) {
    // Forward the owned input batch (idle at park); no read lock carried.
    output_batches.push_back(partitioned_input_data->get_data_batches()[0]);
  } else {
    auto merged_batch = gpu_merge_impl::concat(input_batches, stream, *space, batch_telemetry());
    output_batches.push_back(std::move(merged_batch));
  }
  return std::make_unique<partitioned_operator_data>(output_batches, partition_idx, *placement);
}

void sirius_physical_concat::sink(const operator_data& output_data, ::cuda::stream_ref stream)
{
  nvtx_scoped_range nvtx_range{"sirius_physical_concat::sink"};
  auto partitioned_output_data = dynamic_cast<const partitioned_operator_data*>(&output_data);
  if (partitioned_output_data == nullptr) {
    throw std::runtime_error("CONCAT sink requires partitioned output data");
  }
  auto const partition_idx_opt = partitioned_output_data->get_partition_idx();
  if (!partition_idx_opt.has_value()) {
    throw std::runtime_error("sirius_physical_concat: output_data carries no partition index");
  }
  auto partition_idx = *partition_idx_opt;
  for (auto& batch : partitioned_output_data->get_data_batches()) {
    for (auto& next_port_info : next_port_after_sink) {
      next_port_info.next_operator->push_data_batch_partitioned(
        next_port_info.next_operator_port_name, batch, partition_idx);
    }
  }
  // Consumers poll partition_output_complete under their own mutex, so pushing under `lock`
  // could deadlock. Retire the claim only after every push has landed.
  std::lock_guard<std::mutex> lg(lock);
  if (partition_idx < _unsunk_groups.size() && _unsunk_groups[partition_idx] > 0) {
    --_unsunk_groups[partition_idx];
  }
}

bool sirius_physical_concat::partition_output_complete(std::size_t partition_idx)
{
  std::unique_lock<std::mutex> lg(lock, std::try_to_lock);
  if (!lg.owns_lock() || ports.size() != 1) { return false; }
  auto const port_ptr = ports.begin()->second;
  // Check the source first: once it has finished, nothing new reaches the input repository.
  if (!is_source_pipeline_finished() || port_ptr->repo == nullptr) { return false; }
  if (partition_idx >= port_ptr->repo->num_partitions() ||
      port_ptr->repo->size(partition_idx) != 0) {
    return false;
  }
  return partition_idx >= _unsunk_groups.size() || _unsunk_groups[partition_idx] == 0;
}

bool concat_partition_output_complete(sirius_physical_operator::port const& port,
                                      std::size_t partition_idx)
{
  if (!port.src_pipeline) { return false; }
  auto* const producer = port.src_pipeline->get_sink().get();
  if (producer == nullptr || producer->type != SiriusPhysicalOperatorType::CONCAT ||
      port.src_pipeline->get_source().get() != producer) {
    return false;
  }
  return producer->Cast<sirius_physical_concat>().partition_output_complete(partition_idx);
}

std::string sirius_physical_concat::get_name() const { return "CONCAT"; }

bool sirius_physical_concat::is_source() const { return true; }

bool sirius_physical_concat::is_sink() const { return true; }

MemoryBarrierType sirius_physical_concat::input_barrier_for(
  sirius_physical_operator const& producer) const
{
  using T = SiriusPhysicalOperatorType;
  if (producer.type == T::PARTITION || producer.type == T::UNGROUPED_AGGREGATE ||
      producer.type == T::TOP_N || producer.type == T::SORT_PARTITION) {
    return MemoryBarrierType::PARTIAL;
  }
  return sirius_physical_operator::input_barrier_for(producer);
}

void sirius_physical_concat::set_concat_all(bool concat_all)
{
  std::lock_guard<std::mutex> lg(lock);
  if (_input_claimed && _concat_all != concat_all) {
    throw std::logic_error("CONCAT requirement changed after the first input claim");
  }
  _concat_all = concat_all;
}

std::size_t sirius_physical_concat::no_history_peak_memory_estimate(
  const op::input_stats& stats) const
{
  if (stats.num_batches <= 1) { return 0; }
  return stats.bytes;
}

}  // namespace op
}  // namespace sirius
