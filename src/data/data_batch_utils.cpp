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

#include "data/data_batch_utils.hpp"

#include "compression/simpatico_compressed_representation.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"

#include <cudf/utilities/traits.hpp>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/disk_data_representation.hpp>
#include <cucascade/memory/column_metadata.hpp>

#include <algorithm>
#include <mutex>
#include <new>
#include <unordered_set>
#include <vector>

namespace sirius {

namespace {

struct tracked_partition_batches {
  std::mutex mutex;
  std::unordered_set<cucascade::data_batch const*> batches;
};

tracked_partition_batches& tracked_partitions()
{
  static tracked_partition_batches batches;
  return batches;
}

class partition_buffer_probe final : public cucascade::idata_batch_probe {
 public:
  explicit partition_buffer_probe(std::unique_ptr<cucascade::idata_batch_probe> probe)
    : _probe(std::move(probe))
  {
  }

  ~partition_buffer_probe() override { invalidate(); }

  void mark(cucascade::data_batch const& batch)
  {
    auto& registry = tracked_partitions();
    std::lock_guard lock(registry.mutex);
    registry.batches.insert(&batch);
    _batch = &batch;
  }

  void created(std::uint64_t id, cucascade::idata_representation const& data) noexcept override
  {
    _probe->created(id, data);
  }

  void conversion_started(cucascade::idata_representation const& data,
                          cucascade::memory::memory_space const* target) noexcept override
  {
    _probe->conversion_started(data, target);
  }

  void conversion_completed(cucascade::idata_representation const& data,
                            bool success) noexcept override
  {
    if (success) { invalidate(); }
    _probe->conversion_completed(data, success);
  }

  void data_replaced(cucascade::idata_representation const& data) noexcept override
  {
    invalidate();
    _probe->data_replaced(data);
  }

 private:
  void invalidate() noexcept
  {
    if (!_batch) { return; }
    auto& registry = tracked_partitions();
    std::lock_guard lock(registry.mutex);
    registry.batches.erase(_batch);
    _batch = nullptr;
  }

  std::unique_ptr<cucascade::idata_batch_probe> _probe;
  cucascade::data_batch const* _batch = nullptr;
};

/// Row count of the first column in @p columns, or `std::nullopt` when there are no columns.
std::optional<std::size_t> first_column_rows(
  std::vector<cucascade::memory::column_metadata> const& columns)
{
  if (columns.empty()) { return std::nullopt; }
  return static_cast<std::size_t>(columns.front().num_rows);
}

}  // namespace

std::shared_ptr<cucascade::data_batch> copy_partition_data_batch(
  cudf::table_view const& view,
  cucascade::memory::memory_space& space,
  ::cuda::stream_ref stream,
  telemetry::batch_telemetry_info const& telemetry)
{
  auto table    = std::make_unique<cudf::table>(view, stream, space.get_default_allocator());
  using manager = memory::sirius_memory_reservation_manager;
  if (view.num_rows() == 0 || view.num_columns() == 0 ||
      manager::gpu_allocation_tracking_scope(space) !=
        manager::allocation_tracking_scope::PER_THREAD ||
      !std::all_of(view.begin(), view.end(), [](auto const& column) {
        return (cudf::is_fixed_width(column.type()) && column.num_children() == 0) ||
               column.type().id() == cudf::type_id::STRING;
      })) {
    return make_data_batch(std::move(table), space, stream, telemetry);
  }

  auto representation =
    cucascade::gpu_table_representation::make_written_on(std::move(table), space, stream);
  auto const id = get_next_batch_id();
  auto probe    = std::make_unique<partition_buffer_probe>(
    telemetry::quent_data_batch_probe::create(telemetry, id));
  auto* proof = probe.get();
  auto batch  = cucascade::data_batch::make(id, std::move(representation), std::move(probe));
  try {
    proof->mark(*batch);
  } catch (std::bad_alloc const&) {
    // The producer's output remains usable even if optional provenance cannot be recorded.
  }
  return batch;
}

bool has_tracked_partition_buffers(cucascade::data_batch const& batch)
{
  auto& registry = tracked_partitions();
  std::lock_guard lock(registry.mutex);
  return registry.batches.contains(&batch);
}

std::optional<std::size_t> representation_num_rows(cucascade::idata_representation const& data)
{
  if (auto const* gpu = dynamic_cast<cucascade::gpu_table_representation const*>(&data)) {
    auto const view = gpu->get_table_view();
    if (view.num_columns() == 0) { return std::nullopt; }
    return static_cast<std::size_t>(view.num_rows());
  }
  if (auto const* host = dynamic_cast<cucascade::host_data_representation const*>(&data)) {
    auto const& table = host->get_host_table();
    if (!table) { return std::nullopt; }
    return first_column_rows(table->columns);
  }
  if (auto const* disk = dynamic_cast<cucascade::disk_data_representation const*>(&data)) {
    return first_column_rows(disk->get_disk_table().columns);
  }
  if (auto const* compressed = dynamic_cast<simpatico_compressed_representation const*>(&data)) {
    return static_cast<std::size_t>(compressed->num_rows());
  }
  return std::nullopt;
}

batch_rows_and_bytes get_batch_rows_and_bytes(cucascade::data_batch const& batch)
{
  auto const read_only = batch.to_read_only();
  auto const* data     = read_only.get_data();
  if (data == nullptr) { return {}; }
  return {.rows  = representation_num_rows(*data),
          .bytes = data->get_uncompressed_data_size_in_bytes()};
}

}  // namespace sirius
