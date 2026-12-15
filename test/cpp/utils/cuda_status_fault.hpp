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

#include <cuda_runtime_api.h>

#include <catch.hpp>

#include <chrono>
#include <cstddef>
#include <functional>
#include <vector>

namespace cucascade::memory {
class fixed_size_host_memory_resource;
}

namespace sirius::test {
// One-shot CUDA failure, armed only after test setup. Readiness faults target
// the calling thread; acquisition faults target the next worker acquisition.
// These wrappers are linked into the isolated test executable, never production.
// Until it is destroyed, a calling-thread fault also records each stream that receives a peer copy,
// a `sirius::cuda::device_copy_batch::enqueue`, an event record, or a synchronize_stream_unjoined
// failure on that thread, and whether a later synchronization of that stream succeeded.
// A launch_kernel fault also records successful launches.
class scoped_cuda_status_fault {
 public:
  // acquire_stream targets the next pool acquisition on any thread, after @p skip acquisitions
  // that succeed, allowing a prefetch worker to observe a typed failure without poisoning the
  // device.
  // launch_kernel fails cuLaunchKernel with the driver result of the same value as the status.
  // synchronize_stream reports its failure after the stream's work retires, while
  // synchronize_stream_unjoined fails without waiting and leaves that work pending. Until a
  // synchronize_stream fault that names a stream fires, including while it skips waits, the
  // calling thread's cudaStreamQuery reports that stream busy, so a caller that waits only for a
  // busy stream still makes every wait the fault counts; one that polls until the stream is idle
  // never consumes the fault. copy_batch targets `cudaMemcpyBatchAsync` calls made by Sirius and
  // submits a real one-entry prefix before failing; enqueue_copy_batch fails
  // `sirius::cuda::device_copy_batch::enqueue`, whose batch call libcudf makes, before submitting
  // anything. select_device fails `cudaSetDevice` without switching, leaving the previous
  // device current.
  enum operation {
    wait_event                  = 1,
    synchronize_device          = 2,
    acquire_stream              = 3,
    copy_device_to_host         = 4,
    copy_host_to_device         = 5,
    synchronize_stream          = 6,
    copy_batch                  = 7,
    copy_peer                   = 8,
    enqueue_copy_batch          = 9,
    record_event                = 10,
    create_event                = 11,
    synchronize_stream_unjoined = 12,
    synchronize_event           = 13,
    launch_kernel               = 14,
    select_device               = 15
  };
  // Per-stream counts of successful, non-empty device_copy_batch::enqueue calls observed on this
  // thread before the armed fault matched and during an active injected delay.
  struct copy_batch_stream_activity {
    cudaStream_t stream      = nullptr;
    std::size_t before_match = 0;
    // Enqueues on this stream while an injected delay held another stream and before this stream
    // waited on any event causally ordered after that delay.
    std::size_t during_delay_unblocked = 0;
  };
  // When the faulting call has a non-null stream, @p delay queues a host callback that sleeps for
  // that duration, holding up later work on the stream. Most wrappers queue the callback before
  // calling CUDA; synchronize_stream queues it after the real wait. create_event, select_device
  // and synchronize_device ignore @p delay, and acquire_stream requires it to be zero. Passing
  // cudaSuccess as @p status injects no error. @p on_match runs on the faulting thread immediately
  // after matching the selected call, before returning a fault or invoking the real CUDA call.
  // The callback must not throw.
  scoped_cuda_status_fault(operation op,
                           cudaError_t status,
                           std::size_t skip                = 0,
                           cudaStream_t matching_stream    = nullptr,
                           std::chrono::milliseconds delay = {},
                           std::function<void()> on_match  = {});
  ~scoped_cuda_status_fault();
  scoped_cuda_status_fault(scoped_cuda_status_fault const&)            = delete;
  scoped_cuda_status_fault& operator=(scoped_cuda_status_fault const&) = delete;
  // Replaces the armed calling-thread fault with a new one-shot specification while keeping this
  // guard's lifetime and recorded stream history intact. Safe to invoke from @p on_match to chain
  // a follow-up fault (such as failing cleanup synchronization after a submission failure). Throws
  // std::invalid_argument for acquire_stream or no-op specifications and std::logic_error if no
  // calling-thread fault is currently armed.
  void rearm(operation op,
             cudaError_t status,
             std::size_t skip                = 0,
             cudaStream_t matching_stream    = nullptr,
             std::chrono::milliseconds delay = {},
             std::function<void()> on_match  = {});
  bool consumed() const noexcept;
  // Stream passed to the most recently matched calling-thread CUDA call, or nullptr if none
  cudaStream_t matched_stream() const noexcept;
  // Distinct recorded streams, including those of injected failures
  std::size_t observed_stream_count() const noexcept;
  bool all_submitted_streams_joined() const noexcept;
  // Recorded submissions this thread made to other streams while @p delay still held the faulting
  // call's stream
  std::size_t submissions_during_delay() const noexcept;
  // The stream held by an active or completed injected delay, or nullptr if none was delayed.
  [[nodiscard]] cudaStream_t delayed_stream() const noexcept;
  // Per-stream device_copy_batch::enqueue activity recorded on this thread.
  [[nodiscard]] std::vector<copy_batch_stream_activity> copy_batch_activity() const;
  // Whether a recorded synchronization reported cudaErrorInvalidResourceHandle
  bool invalid_join() const noexcept;

 private:
  operation operation_;
};

struct cuda_transfer_observation {
  std::size_t synchronizations              = 0;
  std::size_t batch_submissions             = 0;
  std::size_t partial_batch_submissions     = 0;
  std::size_t synchronizations_with_staging = 0;
};

// Observe only this thread's calls between setup and readback/teardown. HOST bytes above the
// resource's initial allocation count show that staging is still retained when each join begins.
class scoped_cuda_transfer_observer {
 public:
  explicit scoped_cuda_transfer_observer(
    cucascade::memory::fixed_size_host_memory_resource const& staging_resource);
  ~scoped_cuda_transfer_observer();
  scoped_cuda_transfer_observer(scoped_cuda_transfer_observer const&)            = delete;
  scoped_cuda_transfer_observer& operator=(scoped_cuda_transfer_observer const&) = delete;
  [[nodiscard]] cuda_transfer_observation snapshot() const noexcept;
};

// One-shot cudaMemPoolGetAccess failure for one pool and accessor, from any thread. The first
// @p skip matching queries succeed.
class scoped_pool_access_fault {
 public:
  scoped_pool_access_fault(cudaMemPool_t pool, int accessor, std::size_t skip, cudaError_t status);
  ~scoped_pool_access_fault();
  scoped_pool_access_fault(scoped_pool_access_fault const&)            = delete;
  scoped_pool_access_fault& operator=(scoped_pool_access_fault const&) = delete;
  bool consumed() const;
};
}  // namespace sirius::test
