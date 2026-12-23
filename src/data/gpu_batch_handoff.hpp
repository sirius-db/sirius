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

#pragma once

#include "telemetry/data_batch_probe.hpp"

#include <cuda/stream>

#include <cstddef>
#include <memory>
#include <utility>

namespace cucascade {
class data_batch;
class read_only_data_batch;
namespace memory {
class memory_space;
}
}  // namespace cucascade

namespace sirius::gpu_handoff {

/// Accounting information independent of the owner being transferred.
struct batch_footprint {
  std::size_t logical_bytes;
  std::size_t resident_gpu_bytes;
};

/// The producer guarantees allocator and stream lifetime, a writer event covering
/// all writes and exclusive mutation rights through downstream adoption. Validation
/// rejects borrowed tables. No input read lock may cross a thread boundary.
struct prepared_local_batch {
  std::shared_ptr<cucascade::data_batch> batch;
  std::size_t logical_bytes{0};
  std::size_t resident_gpu_bytes{0};
  [[nodiscard]] batch_footprint footprint() const noexcept
  {
    return {logical_bytes, resident_gpu_bytes};
  }
};

// Only validation may issue this move-only proof. The producer transfers mutation rights
// at preparation, including for any aliases, until the recipient takes over.
class validated_local_batch {
 public:
  validated_local_batch(validated_local_batch&&) noexcept = default;
  [[nodiscard]] prepared_local_batch const& view() const noexcept { return _payload; }
  /// Validate the owner and raise understated byte counts to the computed estimates.
  /// The resident estimate bounds the buffer sizes reported by cudf::table::alloc_size()
  /// after per-buffer alignment. A shrunk rmm::device_buffer can retain additional
  /// capacity that validation cannot observe (see #3245).
  [[nodiscard]] static validated_local_batch validate(prepared_local_batch payload);
  [[nodiscard]] prepared_local_batch take() &&;

 private:
  explicit validated_local_batch(prepared_local_batch payload) : _payload(std::move(payload)) {}
  prepared_local_batch _payload;
};

/// Upper bound on the buffer sizes reported by cudf::table::alloc_size() for an owned
/// GPU table, accounting for per-buffer CUDA allocation alignment.
/// A shrunk rmm::device_buffer can retain capacity beyond its reported size, so this
/// estimate can understate the actual retained GPU memory (see #3245).
/// A borrowed table does not identify its backing buffers.
///
/// The data_batch overload acquires a shared read lock via to_read_only(); callers that already
/// hold read_only_data_batch (or a thread-bound view owning one on the current thread) must use
/// the read_only_data_batch overload or compute the bound before acquiring the view's read lock.
[[nodiscard]] std::size_t estimate_resident_gpu_bytes(cucascade::read_only_data_batch const& batch);
[[nodiscard]] std::size_t estimate_resident_gpu_bytes(cucascade::data_batch const& batch);

/// RAII guard ensuring an untransferred source GPU batch cannot release device buffers or unlock
/// a backing read_only_data_batch ahead of its recorded writer event on any early return,
/// admission rejection, or exception unwind.
class source_handoff_guard {
 public:
  explicit source_handoff_guard(std::shared_ptr<cucascade::data_batch>& batch) noexcept
    : _batch(&batch)
  {
  }
  source_handoff_guard(source_handoff_guard const&)            = delete;
  source_handoff_guard& operator=(source_handoff_guard const&) = delete;

  void release() noexcept { _batch = nullptr; }
  ~source_handoff_guard() noexcept;

 private:
  std::shared_ptr<cucascade::data_batch> const* _batch{nullptr};
};

/// A refused rvalue may be a temporary. Order its possible last release after
/// the pending writer without taking ownership or materializing a view.
void fence_refused_handoff(std::shared_ptr<cucascade::data_batch>& batch);

/// Fence a pending writer and validate an independently owned table without copying it.
[[nodiscard]] validated_local_batch prepare_local_handoff(
  std::shared_ptr<cucascade::data_batch> source_batch);

/// Producer operation on the owning CPU thread, under the task reservation.
/// Keep the borrowed source alive through stream completion, including exceptions.
/// This function does not publish the copy or acquire an Exchange permit.
[[nodiscard]] std::shared_ptr<cucascade::data_batch> copy_for_exchange(
  cucascade::read_only_data_batch const& input,
  cucascade::memory::memory_space& target,
  ::cuda::stream_ref stream,
  telemetry::batch_telemetry_info const& telemetry);

/// Validate and fence a borrowed owner. On exception the producer still
/// owns the writer and must ensure it completes before any final release.
[[nodiscard]] batch_footprint inspect_owned_batch(cucascade::data_batch const& batch);
void inspect_owned_batch(prepared_local_batch& prepared);

}  // namespace sirius::gpu_handoff
