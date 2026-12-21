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

#include "data/gpu_batch_handoff.hpp"

#include "data/data_batch_utils.hpp"
#include "data/gpu_batch_footprint.hpp"
#include "sirius/exception.hpp"

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/error.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/cuda/event.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace sirius::gpu_handoff {
namespace {

// An rvalue refusal must also protect temporaries. Coalesce consecutive
// retries on this thread without owning a batch. A still-pending marker
// precedes the registered reader, so no mutable access could have replaced
// the writer. A completed marker (or reused address) proves nothing.
struct refused_fence {
  std::weak_ptr<cucascade::data_batch> owner;
  std::optional<cucascade::cuda::cuda_event> marker;
};

// Never take columns out of the table to change their free stream: a partial rebind can
// release untouched columns during unwinding, before an outer catch can wait for the writer.
// A dedicated stream avoids coupling reclamation to unrelated work on a pooled stream.
void fence_pending_writer(cucascade::read_only_data_batch const& ro,
                          cucascade::gpu_table_representation const& gpu,
                          refused_fence* retry = nullptr)
{
  cucascade::cuda::cuda_event_view const writer{gpu.get_writer_event()};
  auto const status = writer.query_raw_status();
  if (status == cudaSuccess) { return; }
  if (status != cudaErrorNotReady) { RMM_CUDA_TRY(status); }
  rmm::cuda_set_device_raii const device{rmm::cuda_device_id{gpu.get_device_id()}};
  rmm::cuda_stream fence{rmm::cuda_stream::flags::non_blocking};
  writer.wait(fence);
  if (retry) retry->marker.emplace().record(fence);
  ro.record_reader_event(fence);
}

// No allocation or table mutation on unwind, including failure to register the fence.
void protect_abandoned_batch(cucascade::data_batch const& batch) noexcept
{
  auto const ro    = batch.to_read_only();
  auto const event = ro.get_writer_event();
  if (!event) { return; }
  cucascade::cuda::cuda_event_view const writer{event};
  if (writer.query_raw_status() != cudaSuccess) { (void)writer.synchronize_no_throw(); }
}

[[nodiscard]] cucascade::gpu_table_representation const& require_gpu_table_with_writer_event(
  cucascade::read_only_data_batch const& ro)
{
  auto const* data = ro.get_data();
  if (data == nullptr || ro.get_current_tier() != cucascade::memory::Tier::GPU) {
    throw sirius::invalid_input_exception("GPU handoff: batch does not hold a GPU representation");
  }
  auto const* gpu_repr = dynamic_cast<cucascade::gpu_table_representation const*>(data);
  if (gpu_repr == nullptr) {
    throw sirius::invalid_input_exception(
      "GPU handoff: batch does not hold a gpu_table_representation");
  }
  if (gpu_repr->get_writer_event() == nullptr) {
    throw sirius::invalid_input_exception("GPU handoff: GPU batch has no recorded writer event");
  }
  return *gpu_repr;
}

}  // namespace

source_handoff_guard::~source_handoff_guard() noexcept
{
  if (_batch != nullptr && *_batch != nullptr) { protect_abandoned_batch(**_batch); }
}

void fence_refused_handoff(std::shared_ptr<cucascade::data_batch>& batch)
{
  if (!batch) throw sirius::invalid_input_exception("GPU handoff: null batch");
  source_handoff_guard guard{batch};
  auto ro = batch->to_read_only();
  thread_local refused_fence retry;
  // Check the control block before locking. Promoting an unrelated weak
  // owner could make this thread its last releaser during a concurrent drop.
  if (!retry.marker || retry.owner.owner_before(batch) || batch.owner_before(retry.owner) ||
      retry.owner.lock() != batch || retry.marker->view().query_raw_status() != cudaErrorNotReady) {
    retry.owner.reset();
    retry.marker.reset();
    fence_pending_writer(ro, require_gpu_table_with_writer_event(ro), &retry);
    if (retry.marker) retry.owner = batch;
  }
  guard.release();
}

batch_footprint inspect_owned_batch(cucascade::data_batch const& batch)
{
  auto const ro        = batch.to_read_only();
  auto const& gpu_repr = require_gpu_table_with_writer_event(ro);
  if (!gpu_repr.owns_table()) {
    throw sirius::invalid_input_exception(
      "GPU handoff: prepared batch must hold an owned GPU table");
  }
  fence_pending_writer(ro, gpu_repr);
  return {gpu_repr.get_size_in_bytes(), detail::estimate_resident_gpu_bytes_from_repr(gpu_repr)};
}

void inspect_owned_batch(prepared_local_batch& prepared)
{
  if (!prepared.batch) throw sirius::invalid_input_exception("GPU handoff: null batch");
  auto const bytes            = inspect_owned_batch(*prepared.batch);
  prepared.logical_bytes      = std::max(prepared.logical_bytes, bytes.logical_bytes);
  prepared.resident_gpu_bytes = std::max(prepared.resident_gpu_bytes, bytes.resident_gpu_bytes);
}

validated_local_batch validated_local_batch::validate(prepared_local_batch payload)
{
  source_handoff_guard guard{payload.batch};
  inspect_owned_batch(payload);
  guard.release();
  return validated_local_batch{std::move(payload)};
}

prepared_local_batch validated_local_batch::take() &&
{
  if (!_payload.batch) throw sirius::invalid_input_exception("GPU handoff: consumed handoff");
  return std::move(_payload);
}

validated_local_batch prepare_local_handoff(std::shared_ptr<cucascade::data_batch> source_batch)
{
  return validated_local_batch::validate({.batch = std::move(source_batch)});
}

std::shared_ptr<cucascade::data_batch> copy_for_exchange(
  cucascade::read_only_data_batch const& input,
  cucascade::memory::memory_space& target,
  ::cuda::stream_ref stream,
  telemetry::batch_telemetry_info const& telemetry)
{
  auto const& gpu = require_gpu_table_with_writer_event(input);
  int device{};
  if (!stream.get() || target.get_tier() != cucascade::memory::Tier::GPU ||
      cudaStreamGetDevice(stream.get(), &device) != cudaSuccess || device != gpu.get_device_id() ||
      device != target.get_device_id()) {
    throw sirius::invalid_input_exception(
      "exchange copy requires a stream and GPU on the source device");
  }
  rmm::cuda_set_device_raii current{rmm::cuda_device_id{device}};
  gpu.wait_for_writer(stream);
  auto table =
    std::make_unique<cudf::table>(gpu.get_table_view(), stream, target.get_default_allocator());
  return sirius::make_data_batch(std::move(table), target, stream, telemetry);
}

}  // namespace sirius::gpu_handoff
