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

#pragma once

#include "compression/simpatico_compressed_representation.hpp"
#include "data/spill_io_stats.hpp"
#include "log/logging.hpp"
#include "sirius/exception.hpp"

#include <cuda/stream>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/cudf/host_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <data/data_batch_utils.hpp>
#include <data/sirius_converter_registry.hpp>

#include <algorithm>
#include <chrono>
#include <memory>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <thread>
#include <tuple>
#include <utility>
#include <variant>

namespace sirius {
namespace pipeline {

struct lock_to_existing_batch {
  cucascade::read_only_data_batch ro_lock;
};

// A new batch was created to appropriately prepare the batch.
// The ro_lock is a lock on this new batch which may be stored for
// future reference.
struct lock_to_new_batch {
  std::shared_ptr<cucascade::data_batch> new_batch;
  cucascade::read_only_data_batch ro_lock;
};

using lock_and_prepare_batch_result = std::variant<lock_to_existing_batch, lock_to_new_batch>;

namespace detail {

/// Orders work enqueued next on @p stream after the writer of @p data when it is a GPU table. Any
/// other representation has no writer to wait for.
inline void wait_for_gpu_writer(const cucascade::idata_representation* data,
                                ::cuda::stream_ref stream)
{
  if (auto const* gpu = dynamic_cast<const cucascade::gpu_table_representation*>(data)) {
    gpu->wait_for_writer(stream);
  }
}

/**
 * @brief Rebind the deallocation of @p batch to @p stream, so its buffers return to that stream's
 * free list.
 *
 * Tries the exclusive lock without blocking on other readers and skips the rebind when the lock is
 * unavailable. Rebinds only a batch that lies in the GPU space @p stream belongs to, after waiting
 * for the batch's writer.
 *
 * @param target_space  Space @p stream belongs to; nullptr means the batch's current space.
 */
inline void try_rebind_stream(const std::shared_ptr<cucascade::data_batch>& batch,
                              const cucascade::memory::memory_space* target_space,
                              ::cuda::stream_ref stream)
{
  if (std::optional<cucascade::mutable_data_batch> mut = batch->try_to_mutable()) {
    const auto* current_space = mut->get_memory_space();
    const auto* rebind_target = target_space != nullptr ? target_space : current_space;
    if (current_space != nullptr && rebind_target != nullptr &&
        current_space->get_id() == rebind_target->get_id() &&
        rebind_target->get_tier() == cucascade::memory::Tier::GPU) {
      wait_for_gpu_writer(mut->get_data(), stream);
      mut->rebind_stream(stream);
    }
  }
}

}  // namespace detail

/**
 * @brief Take the exclusive lock an in-place conversion needs, observing @p stop.
 *
 * data_batch::to_mutable() cannot be interrupted, and a reader whose GPU completion could not
 * be confirmed keeps its shared lock for as long as the runtime lives. A task parked behind it
 * would never return its work lease, so query retirement and shutdown would hang. With a stop
 * token the non-blocking form is retried until the query stops; without one the wait blocks.
 *
 * An uncontended batch is locked on the first attempt. Under contention the retries back off
 * from 50 microseconds to one millisecond: try_to_mutable() also fails while a reader's GPU
 * event is pending, which to_mutable() would wait on directly, and that wait is usually short.
 * This is polling, so neither the added latency nor the time to observe a stop is bounded by
 * the interval alone.
 *
 * The caller holds no lock on @p batch, so a stop leaves nothing to release.
 *
 * @throws sirius::wait_stopped if @p stop is requested before the lock is acquired.
 */
inline cucascade::mutable_data_batch acquire_mutable_batch(
  const std::shared_ptr<cucascade::data_batch>& batch, std::stop_token const& stop)
{
  if (!stop.stop_possible()) { return batch->to_mutable(); }
  auto wait = std::chrono::microseconds(50);
  for (;;) {
    if (std::optional<cucascade::mutable_data_batch> mut = batch->try_to_mutable()) {
      return std::move(*mut);
    }
    if (stop.stop_requested()) {
      throw sirius::wait_stopped(
        "lock_and_prepare_batch: the query stopped while another reader held the batch");
    }
    // data_batch has no timed or cancellable exclusive lock, so retry.
    std::this_thread::sleep_for(wait);
    wait = std::min(wait * 2, std::chrono::microseconds(1000));
  }
}

namespace detail {

/// A spill can win the interval between releasing exclusive access and taking the next
/// reader. Only the space protected by the reader we return is authoritative.
inline std::optional<lock_and_prepare_batch_result> lock_in_space(
  const std::shared_ptr<cucascade::data_batch>& batch,
  const cucascade::memory::memory_space* target_space,
  ::cuda::stream_ref stream,
  std::stop_token const& stop,
  auto&& acquire_reader)
{
  constexpr int max_conversions = 3;
  for (int attempt = 0;; ++attempt) {
    cucascade::read_only_data_batch read_accessor = acquire_reader();
    auto const* space                             = read_accessor.get_memory_space();
    if (space == nullptr) { return std::nullopt; }
    if (target_space == nullptr || space->get_id() == target_space->get_id()) {
      wait_for_gpu_writer(read_accessor.get_data(), stream);
      return lock_to_existing_batch{.ro_lock = std::move(read_accessor)};
    }
    if (attempt == max_conversions) {
      SIRIUS_LOG_ERROR("Batch {} moved before read lock after {} preparation attempts",
                       batch->get_batch_id(),
                       attempt);
      return std::nullopt;
    }
    auto& registry = sirius::converter_registry::get();

    switch (target_space->get_tier()) {
      case cucascade::memory::Tier::GPU: {
        if (read_accessor.get_current_tier() == cucascade::memory::Tier::GPU) {
          // Cross-GPU: clone into the target space under the shared lock. The source is never
          // exclusively locked or mutated. clone_to routes through convert_gpu_to_gpu, which waits
          // on the source's writer event and synchronizes its copy stream before returning, so
          // holding read_accessor across the call is sufficient ordering and the copy is complete
          // when it returns. No normalize_gpu_list_offsets here: that fixup only reverses the
          // INT64 offsets promotion of host->GPU reconstruction, and a GPU->GPU copy preserves the
          // source's column types (a GPU-resident source is already normalized — the same-space
          // fast path above depends on that invariant).
          // TODO(dhruv9vats): attach a DataBatch probe so compute IDs resolve to a traced clone.
          auto clone = read_accessor.clone_to<cucascade::gpu_table_representation>(
            registry, get_next_batch_id(), target_space, stream);
          return lock_to_new_batch{
            .new_batch = clone,
            .ro_lock   = clone->to_read_only(),
          };
          // read_accessor to the original batch dropped.
        }

        // HOST/DISK -> GPU upgrade/readback: convert in place (move), freeing the spilled copy
        std::ignore =
          cucascade::data_batch::to_idle(std::move(read_accessor));  // release the read lock
        cucascade::mutable_data_batch mut_accessor = acquire_mutable_batch(batch, stop);

        // this upgrade to mutable is not atomic (shared released, then exclusive acquire): a
        // concurrent consumer of a shared spilled batch may have converted it in the gap.
        // Re-dispatch on the state observed under the exclusive lock:
        const auto* current_space = mut_accessor.get_memory_space();
        bool const already_in_target =
          current_space != nullptr && current_space->get_id() == target_space->get_id();
        if (!already_in_target && mut_accessor.get_current_tier() == cucascade::memory::Tier::GPU) {
          // Upgraded to a DIFFERENT GPU in the gap: never move a GPU-resident batch cross-device
          // (that would steal it from the device that just materialized it) — clone instead. The
          // clone happens under the exclusive lock we already hold; pinning the state here avoids
          // yet another non-atomic lock transition.
          // TODO(dhruv9vats): attach a DataBatch probe so compute IDs resolve to a traced clone.
          auto clone = mut_accessor.clone_to<cucascade::gpu_table_representation>(
            registry, sirius::get_next_batch_id(), target_space, stream);
          return lock_to_new_batch{
            .new_batch = clone,
            .ro_lock   = clone->to_read_only(),
          };
          // mut_accessor to the original batch dropped.
        }
        if (!already_in_target) {
          auto const source_tier  = mut_accessor.get_current_tier();
          auto const source_bytes = mut_accessor.get_data()->get_size_in_bytes();
          auto const compressed   = is_simpatico_compressed_representation(mut_accessor.get_data());
          auto const started      = std::chrono::steady_clock::now();
          mut_accessor.convert_to<cucascade::gpu_table_representation>(
            registry, target_space, stream);
          spill::io_stats::get().record_reload(source_tier,
                                               source_bytes,
                                               mut_accessor.get_data()->get_size_in_bytes(),
                                               spill::micros_since(started),
                                               compressed);
        }

        break;
      }
      case cucascade::memory::Tier::HOST: {
        // release the read lock to get mutable access
        std::ignore = cucascade::data_batch::to_idle(std::move(read_accessor));
        cucascade::mutable_data_batch mut_accessor = acquire_mutable_batch(batch, stop);
        // Same non-atomic-upgrade race as the GPU arm: skip if already in the target space.
        if (mut_accessor.get_memory_space() == nullptr ||
            mut_accessor.get_memory_space()->get_id() != target_space->get_id()) {
          auto host_reservation =
            const_cast<cucascade::memory::memory_space*>(target_space)
              ->make_reservation_or_null(mut_accessor.get_data()->get_size_in_bytes());
          if (host_reservation != nullptr) {
            mut_accessor.convert_to<cucascade::host_data_representation>(
              registry, *host_reservation, stream);
          } else {
            SIRIUS_LOG_WARN(
              "lock_or_prepare_batch: host reservation failed for batch {} ({} bytes) — "
              "proceeding without reservation, converter may OOM",
              mut_accessor.get_batch_id(),
              mut_accessor.get_data()->get_size_in_bytes());
            mut_accessor.convert_to<cucascade::host_data_representation>(
              registry, target_space, stream);
          }
        }
        break;
      }
      default:
        SIRIUS_LOG_ERROR("lock_or_prepare_batch: unsupported target tier for batch {}",
                         read_accessor.get_batch_id());
        return std::nullopt;
    }
  }
}

}  // namespace detail

/**
 * @brief Lock or prepare a single data batch for processing in the requested memory space.
 *
 * Acquires a read-only (shared) lock on the batch. On a memory-space mismatch the behavior
 * depends on where the data currently lives:
 *
 * - GPU -> GPU (cross-device): the batch is cloned into the target space via
 *   read_only_data_batch::clone_to while only the shared lock is held. The source is never
 *   exclusively locked or mutated — concurrent readers (e.g. probe tasks on another GPU sharing
 *   a build batch) proceed during the transfer — and it stays resident in its original space for
 *   consumers local to that device. The returned accessor references the NEW (cloned) batch.
 *   Source lifetime is ownership-driven: whoever still needs the original (repositories, other
 *   tasks) holds a reference to it; once the last reference drops it is freed. The source is
 *   back in the idle state as soon as this function returns, so it is downgrade-eligible.
 *
 * - HOST/DISK -> GPU (upgrade/readback): the batch is upgraded to a mutable (exclusive) lock and
 *   converted in-place, freeing the spilled copy — intentional move semantics for the common
 *   single-consumer case. The returned accessor references the same batch. If a concurrent
 *   consumer converted the batch during the (non-atomic) lock upgrade, the state observed under
 *   the exclusive lock is re-dispatched: same space -> wait for its writer; a different GPU ->
 *   clone (a GPU-resident batch is never moved cross-device); still host/disk -> move as planned.
 *   If another tier move wins the transition back to a reader, retry up to three conversions.
 *
 * @param batch                   The batch to lock/prepare.
 * @param requested_memory_space  Target memory space; may be nullptr to use the batch's current
 *                                space.
 * @param stream                  Consumer CUDA stream, also used for data movement.
 * @param stop                    Ends the wait for the exclusive lock of an in-place conversion
 *                                (see acquire_mutable_batch). Default: wait without a bound.
 * @return A read_only_data_batch holding the shared lock (on the clone for cross-GPU inputs),
 *         or std::nullopt on failure.
 * @throws rmm::out_of_memory  If a GPU memory allocation fails during the conversion or clone.
 * @throws std::runtime_error  If @p stop is requested while waiting for the exclusive lock.
 */
inline std::optional<lock_and_prepare_batch_result> lock_and_prepare_batch(
  const std::shared_ptr<cucascade::data_batch>& batch,
  const cucascade::memory::memory_space* requested_memory_space,
  ::cuda::stream_ref stream,
  std::stop_token const& stop = {})
{
  if (!batch) { return std::nullopt; }

  // A skipped rebind still has its read ordered below. The mismatch path allocates new buffers on
  // the consumer stream, so it needs no rebind.
  detail::try_rebind_stream(batch, requested_memory_space, stream);

  return detail::lock_in_space(
    batch, requested_memory_space, stream, stop, [&] { return batch->to_read_only(); });
}

/**
 * @brief Read-lock a batch where it is, in whatever tier and memory space it currently has.
 *
 * For inputs the consumer reads itself (pipelineable_operator_data::materializes_on_gpu() ==
 * false): no conversion and no cross-GPU clone.
 *
 * A batch that lies in @p stream_memory_space is handled as lock_and_prepare_batch handles a batch
 * already in the requested space: its deallocation is rebound to @p stream, and work enqueued next
 * on @p stream is ordered after the batch's writer. A batch in any other space gets neither. A
 * batch on another GPU must not be bound to a stream of this one, and whatever reads a batch
 * outside the task's space orders itself after the writer, as the cuCascade converters do.
 *
 * @param batch                The batch to lock.
 * @param stream_memory_space  Memory space @p stream belongs to; may be nullptr (no rebind and no
 *                             wait).
 * @param stream               The task's CUDA stream.
 * @return The shared lock on @p batch, or std::nullopt on failure.
 */
inline std::optional<lock_and_prepare_batch_result> lock_batch_in_place(
  const std::shared_ptr<cucascade::data_batch>& batch,
  const cucascade::memory::memory_space* stream_memory_space,
  ::cuda::stream_ref stream)
{
  if (!batch) { return std::nullopt; }
  if (stream_memory_space != nullptr) {
    detail::try_rebind_stream(batch, stream_memory_space, stream);
  }
  cucascade::read_only_data_batch read_accessor = batch->to_read_only();
  const auto* current_space                     = read_accessor.get_memory_space();
  if (current_space == nullptr) { return std::nullopt; }
  // Order the representation this lock protects: the rebind can be skipped, and the batch can
  // change between releasing the exclusive lock and acquiring this shared one.
  if (stream_memory_space != nullptr && current_space->get_id() == stream_memory_space->get_id()) {
    detail::wait_for_gpu_writer(read_accessor.get_data(), stream);
  }
  return lock_to_existing_batch{.ro_lock = std::move(read_accessor)};
}

}  // namespace pipeline
}  // namespace sirius
