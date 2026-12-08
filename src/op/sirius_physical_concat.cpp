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

#include "cuda/concat_column_ops.hpp"
#include "cuda/device_health.hpp"
#include "data/data_batch_utils.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "op/merge/gpu_merge_impl.hpp"
#include "pipeline/sirius_pipeline.hpp"  // IWYU pragma: keep
#include "telemetry/nvtx.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/aligned.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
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

std::size_t aligned_buffer_bytes(std::size_t bytes)
{
  return rmm::align_up(bytes, rmm::CUDA_ALLOCATION_ALIGNMENT);
}

struct concat_buffers {
  std::size_t data    = 0;
  std::size_t offsets = 0;
  std::size_t mask    = 0;

  std::size_t aligned_total_bytes() const
  {
    return memory::saturating_add(
      memory::saturating_add(aligned_buffer_bytes(data), aligned_buffer_bytes(offsets)),
      aligned_buffer_bytes(mask));
  }
};

struct concat_column {
  cudf::data_type type;
  cudf::size_type null_count = 0;
  cudf::type_id offset_type  = cudf::type_id::EMPTY;
  concat_buffers output;
  // Exact data bytes for each compact, independently allocated source column.
  std::vector<std::size_t> source_data_bytes;
};

struct concat_layout {
  memory_space const* space = nullptr;
  cudf::size_type rows      = 0;
  std::size_t source_count  = 0;
  std::vector<concat_column> columns;
};

bool is_string(cudf::data_type type) { return type.id() == cudf::type_id::STRING; }

std::size_t string_offset_bytes(cudf::size_type rows, cudf::type_id offsets)
{
  return (static_cast<std::size_t>(rows) + 1) * cudf::size_of(cudf::data_type{offsets});
}

concat_buffers owned_column_buffers(cudf::column_view const& view, std::size_t data_bytes)
{
  return {.data    = data_bytes,
          .offsets = is_string(view.type())
                       ? string_offset_bytes(view.size(), view.child(0).type().id())
                       : 0,
          .mask    = view.nullable() ? cudf::bitmask_allocation_size_bytes(view.size()) : 0};
}

std::vector<cucascade::memory::column_metadata> const& spilled_columns(
  cucascade::idata_representation const& data)
{
  if (auto const* host = dynamic_cast<cucascade::host_data_representation const*>(&data)) {
    return host->get_host_table()->columns;
  }
  return data.cast<cucascade::disk_data_representation>().get_disk_table().columns;
}

// Raw disk reload keeps the offset type and masks. Host reload drops all-valid masks and
// widens 32-bit string offsets, temporarily retaining the original offsets during the cast.
concat_buffers reloaded_column_buffers(cucascade::memory::column_metadata const& column,
                                       bool from_host)
{
  return {.data    = column.data_size,
          .offsets = column.children.empty()
                       ? 0
                       : (from_host ? string_offset_bytes(column.num_rows, cudf::type_id::INT64)
                                    : column.children.front().data_size),
          .mask    = column.has_null_mask && (!from_host || column.null_count > 0)
                       ? column.null_mask_size
                       : 0};
}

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
  {
    set_preferred_device_id(_layout.space->get_device_id());
  }

  bool exclude_from_memory_history() const noexcept override { return true; }
  bool allow_compressed_spill() const noexcept override { return false; }
  std::size_t get_retry_checkpoint_progress() const noexcept override { return _next_column; }

  std::optional<std::size_t> processing_peak_memory_estimate(
    memory_space const* target_space) const override;

  std::optional<input_materialization_estimate> materialization_memory_estimate(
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
  {
    return target_space == nullptr || target_space == _layout.space;
  }

  concat_layout _layout;
  mutable std::size_t _next_column = 0;
  bool _progressive                = false;
};

std::optional<std::size_t> column_concat_input::processing_peak_memory_estimate(
  memory_space const* target_space) const
{
  if (!matches_target(target_space)) { return std::nullopt; }
  std::vector<std::size_t> release_bytes(_layout.columns.size());
  auto const& batches = get_data_batches();
  for (std::size_t b = 0; b < _layout.source_count; ++b) {
    auto const ro    = batches[b]->to_read_only();
    auto const* data = ro.get_data();
    if (auto const* gpu = dynamic_cast<gpu_table_representation const*>(data)) {
      auto const table = gpu->get_table_view();
      for (auto c = _next_column; c < _layout.columns.size(); ++c) {
        auto const view  = table.column(static_cast<cudf::size_type>(c - _next_column));
        auto const sizes = owned_column_buffers(view, _layout.columns[c].source_data_bytes[b]);
        release_bytes[c] = memory::saturating_add(release_bytes[c], sizes.aligned_total_bytes());
      }
    } else {
      auto const& columns = spilled_columns(*data);
      auto const host     = ro.get_current_tier() == cucascade::memory::Tier::HOST;
      for (auto c = _next_column; c < _layout.columns.size(); ++c) {
        auto const sizes = reloaded_column_buffers(columns[c - _next_column], host);
        release_bytes[c] = memory::saturating_add(release_bytes[c], sizes.aligned_total_bytes());
      }
    }
  }
  // At each allocation, every earlier destination is live and its source allocations have
  // been credited by this tracker. Completed columns from before this attempt are already live.
  std::size_t peak     = 0;
  std::size_t outputs  = 0;
  std::size_t released = 0;
  for (auto c = _next_column; c < _layout.columns.size(); ++c) {
    outputs = memory::saturating_add(outputs, _layout.columns[c].output.aligned_total_bytes());
    if (outputs > released) { peak = std::max(peak, outputs - released); }
    released = memory::saturating_add(released, release_bytes[c]);
  }
  return peak;
}

std::optional<input_materialization_estimate> column_concat_input::materialization_memory_estimate(
  memory_space const* target_space) const
{
  if (!matches_target(target_space)) { return std::nullopt; }
  auto const& batches = get_data_batches();
  std::size_t bytes   = 0;
  std::size_t peak    = 0;
  for (auto const& batch : batches) {
    auto const ro = batch->to_read_only();
    if (ro.get_memory_space() == _layout.space) { continue; }
    auto const host = ro.get_current_tier() == cucascade::memory::Tier::HOST;
    for (auto const& column : spilled_columns(*ro.get_data())) {
      auto const sizes = reloaded_column_buffers(column, host);
      if (host && !column.children.empty() &&
          column.children.front().type_id == static_cast<std::int32_t>(cudf::type_id::INT32)) {
        // The cast finishes before the character buffer is allocated.
        auto const cast_bytes =
          memory::saturating_add(memory::saturating_add(aligned_buffer_bytes(sizes.mask),
                                                        aligned_buffer_bytes(sizes.offsets)),
                                 aligned_buffer_bytes(column.children.front().data_size));
        peak = std::max(peak, memory::saturating_add(bytes, cast_bytes));
      }
      bytes = memory::saturating_add(bytes, sizes.aligned_total_bytes());
    }
  }
  return input_materialization_estimate{.retained_bytes = bytes,
                                        .peak_bytes     = std::max(bytes, peak)};
}

bool supported_column(cudf::column_view const& column)
{
  if (column.offset() != 0 || column.null_count() < 0) { return false; }
  if (cudf::is_fixed_width(column.type())) { return column.num_children() == 0; }
  if (!is_string(column.type()) || column.num_children() != 1) { return false; }
  auto const offsets = column.child(0);
  return (offsets.type().id() == cudf::type_id::INT32 ||
          offsets.type().id() == cudf::type_id::INT64) &&
         !offsets.nullable() && offsets.offset() == 0 && offsets.num_children() == 0 &&
         static_cast<std::size_t>(offsets.size()) == static_cast<std::size_t>(column.size()) + 1;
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
  constexpr auto row_limit = static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max());
  for (auto const& batch : batches) {
    if (batch.use_count() != 1 || batch->get_subscriber_count() != 0) { return std::nullopt; }
    auto owner = batch->try_to_read_only();
    if (!owner || batch.use_count() != 2) { return std::nullopt; }
    auto const* gpu = dynamic_cast<gpu_table_representation const*>(owner->get_data());
    if (!gpu || !gpu->owns_default_allocator_copy() || gpu->get_writer_event() == nullptr) {
      return std::nullopt;
    }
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
    if (layout.source_count == 0) {
      if (!supported_space(*current_space)) { return std::nullopt; }
      layout.space = current_space;
      layout.columns.reserve(view.num_columns());
      for (auto const& column : view) {
        layout.columns.push_back(concat_column{.type = column.type()});
      }
    }
    if (view.num_columns() != static_cast<cudf::size_type>(layout.columns.size())) {
      return std::nullopt;
    }
    for (cudf::size_type c = 0; c < view.num_columns(); ++c) {
      auto const column = view.column(c);
      auto& spec        = layout.columns[static_cast<std::size_t>(c)];
      if (!supported_column(column) || column.type() != spec.type) { return std::nullopt; }
      auto const owned_bytes = gpu->get_column_alloc_size(c);
      auto const buffers     = owned_column_buffers(column, 0);
      auto const overhead    = buffers.offsets + buffers.mask;
      if (!owned_bytes || *owned_bytes < overhead) { return std::nullopt; }
      // PARTITION's cuDF deep copies own compact, zero-based columns. Subtract the offsets
      // and mask from cuDF's total to read exact string bytes without touching device data.
      auto const data_bytes = *owned_bytes - overhead;
      if (!is_string(spec.type) &&
          data_bytes != static_cast<std::size_t>(column.size()) * cudf::size_of(spec.type)) {
        return std::nullopt;
      }
      spec.source_data_bytes.push_back(data_bytes);
      spec.output.data = memory::saturating_add(spec.output.data, data_bytes);
      spec.null_count += column.null_count();
    }
    layout.rows += view.num_rows();
    ++layout.source_count;
  }

  for (auto& spec : layout.columns) {
    if (is_string(spec.type)) {
      if (layout.rows == std::numeric_limits<cudf::size_type>::max() ||
          spec.output.data > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())) {
        return std::nullopt;
      }
      auto const large_offsets =
        spec.output.data >= static_cast<std::size_t>(cudf::strings::get_offset64_threshold());
      if (large_offsets && !cudf::strings::is_large_strings_enabled()) { return std::nullopt; }
      spec.offset_type    = large_offsets ? cudf::type_id::INT64 : cudf::type_id::INT32;
      spec.output.offsets = string_offset_bytes(layout.rows, spec.offset_type);
    }
    if (spec.null_count > 0) {
      spec.output.mask = cudf::bitmask_allocation_size_bytes(layout.rows);
    }
  }
  return layout;
}

void check_concat_cuda(cudaError_t status)
{
  check_cuda_health(status);
  CUDF_CUDA_TRY(status);
}

std::unique_ptr<cudf::column> concatenate_column(concat_column const& spec,
                                                 cudf::size_type rows,
                                                 std::vector<columns> const& sources,
                                                 std::size_t current,
                                                 ::cuda::stream_ref stream,
                                                 rmm::device_async_resource_ref allocator)
{
  auto mask = cudf::create_null_mask(
    rows,
    spec.null_count == 0 ? cudf::mask_state::UNALLOCATED : cudf::mask_state::UNINITIALIZED,
    stream,
    allocator);
  rmm::device_buffer data(spec.output.data, stream, allocator);
  std::unique_ptr<cudf::column> offsets;
  void* offset_data = nullptr;
  if (is_string(spec.type)) {
    offsets     = cudf::make_fixed_width_column(cudf::data_type{spec.offset_type},
                                            rows + 1,
                                            cudf::mask_state::UNALLOCATED,
                                            stream,
                                            allocator);
    offset_data = offsets->mutable_view().head<void>();
  }

  auto* mask_data = reinterpret_cast<cudf::bitmask_type*>(mask.data());
  if (spec.output.mask != 0) {
    check_concat_cuda(cudaMemsetAsync(mask_data, 0, spec.output.mask, stream.get()));
  }
  // Copies of many small segments can share one submission. Larger segments keep the
  // CUDA copy path and grids sized to the number of offsets or mask words.
  constexpr std::size_t min_grouped_sources  = 8;
  constexpr std::size_t max_grouped_bytes    = 64 * 1024;
  constexpr cudf::size_type max_grouped_rows = 4096;
  bool const group_copies =
    sources.size() >= min_grouped_sources &&
    std::ranges::all_of(spec.source_data_bytes,
                        [](auto bytes) { return bytes <= max_grouped_bytes; }) &&
    std::ranges::all_of(sources, [current](auto const& source) {
      return source[current]->size() <= max_grouped_rows;
    });
  cuda::concat_segment_group group;
  std::size_t byte_offset    = 0;
  cudf::size_type row_offset = 0;
  for (std::size_t b = 0; b < sources.size(); ++b) {
    auto const view  = sources[b][current]->view();
    auto const bytes = spec.source_data_bytes[b];
    if (group_copies) {
      auto const input_offsets      = offsets ? view.child(0) : cudf::column_view{};
      auto const last               = b + 1 == sources.size();
      group.segments[group.count++] = {
        .data                     = static_cast<char const*>(view.head()),
        .offsets                  = offsets ? input_offsets.head() : nullptr,
        .validity                 = view.null_mask(),
        .data_bytes               = bytes,
        .output_byte              = byte_offset,
        .output_row               = static_cast<unsigned>(row_offset),
        .rows                     = static_cast<unsigned>(view.size()),
        .wide_offsets             = offsets && input_offsets.type().id() == cudf::type_id::INT64,
        .includes_trailing_offset = last};
      if (group.count == cuda::concat_segment_group::capacity || last) {
        check_concat_cuda(cuda::copy_concat_segments(static_cast<char*>(data.data()),
                                                     offset_data,
                                                     spec.offset_type == cudf::type_id::INT64,
                                                     mask_data,
                                                     group,
                                                     stream));
        group.count = 0;
      }
      byte_offset += bytes;
      row_offset += view.size();
      continue;
    }
    if (bytes != 0) {
      check_concat_cuda(cudaMemcpyAsync(static_cast<std::byte*>(data.data()) + byte_offset,
                                        view.head(),
                                        bytes,
                                        cudaMemcpyDeviceToDevice,
                                        stream.get()));
    }
    if (offsets) {
      auto const input_offsets = view.child(0);
      auto const num_offsets   = view.size() + (b + 1 == sources.size() ? 1 : 0);
      auto* destination =
        static_cast<std::byte*>(offset_data) +
        static_cast<std::size_t>(row_offset) * cudf::size_of(cudf::data_type{spec.offset_type});
      check_concat_cuda(cuda::append_string_offsets(destination,
                                                    spec.offset_type,
                                                    input_offsets.head(),
                                                    input_offsets.type().id(),
                                                    num_offsets,
                                                    static_cast<std::int64_t>(byte_offset),
                                                    stream));
    }
    if (spec.output.mask != 0) {
      check_concat_cuda(
        cuda::append_concat_validity(mask_data, view.null_mask(), row_offset, view.size(), stream));
    }
    byte_offset += bytes;
    row_offset += view.size();
  }
  if (offsets) {
    return cudf::make_strings_column(
      rows, std::move(offsets), std::move(data), spec.null_count, std::move(mask));
  }
  return std::make_unique<cudf::column>(
    spec.type, rows, std::move(data), std::move(mask), spec.null_count);
}

// Allocate the representation and table shell before releasing any inputs. Fill it only
// after the stream completes. Only a suffix saved for retry needs a new writer event.
struct concat_checkpoint_table {
  explicit concat_checkpoint_table(memory_space& space)
  {
    auto owned     = std::make_unique<cudf::table>();
    table          = owned.get();
    representation = std::make_unique<gpu_table_representation>(
      std::move(owned), space, ::cuda::stream_ref{cudaStream_t{nullptr}});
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
  auto const source_count = _layout.source_count;
  std::vector<columns> sources;
  sources.reserve(source_count);
  columns output;
  output.reserve(column_count);

  // Prepare checkpoint storage before taking the tables. Install the first retry slot
  // only after reaching a useful checkpoint.
  std::vector<concat_checkpoint_table> suffix_checkpoints;
  suffix_checkpoints.reserve(source_count);
  for (std::size_t b = 0; b < source_count; ++b) {
    suffix_checkpoints.emplace_back(space);
  }
  concat_checkpoint_table prefix_checkpoint(space);
  prefix_checkpoint.representation->record_writer_event(stream);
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

  for (auto next = start; next < column_count; ++next) {
    auto const current = next - start;
    auto const& spec   = _layout.columns[next];
    std::unique_ptr<cudf::column> column;
    try {
      column = concatenate_column(spec, _layout.rows, sources, current, stream, allocator);
    } catch (rmm::out_of_memory const&) {
      // A failed join must escape as a device failure, never queue an unsafe checkpoint.
      check_concat_cuda(cudaStreamSynchronize(stream.get()));
      // Record every writer before exposing any part of the checkpoint. A CUDA event
      // failure here ends the attempt rather than rescheduling a partial checkpoint.
      for (auto& checkpoint : suffix_checkpoints) {
        checkpoint.representation->record_writer_event(stream);
      }
      for (std::size_t b = 0; b < source_count; ++b) {
        auto& source = sources[b];
        source.erase(source.begin(), source.begin() + current);
        suffix_checkpoints[b].install(owners[b], std::move(source));
      }
      if (next != 0) {
        prefix_checkpoint.install(owners.back(), std::move(output));
        if (start == 0) { append_retry_batch(std::move(prefix_batch)); }
      }
      _next_column = next;
      throw;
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
