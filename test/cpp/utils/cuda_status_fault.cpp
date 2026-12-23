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

// Linked only into sirius_cuda_fault_test, together with the matching --wrap options.
#include "utils/cuda_status_fault.hpp"

#include "cuda/device_copy_batch.hpp"

#include <rmm/detail/error.hpp>

#include <cuda.h>

#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/stream_pool.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace {
using status_fault = sirius::test::scoped_cuda_status_fault;

std::atomic<cudaError_t> acquisition_status{cudaSuccess};
// Acquisitions that still succeed before the armed acquisition fault fires
std::atomic<std::size_t> acquisition_skip{0};

struct submitted_stream {
  cudaStream_t stream = nullptr;
  bool joined         = false;
};

struct thread_fault {
  status_fault::operation operation;
  cudaError_t status;
  std::size_t skip;
  cudaStream_t matching_stream;
  std::chrono::milliseconds delay;
  std::function<void()> on_match;
  bool consumed               = false;
  bool invalid_join           = false;
  cudaStream_t matched_stream = nullptr;
  std::vector<submitted_stream> streams;
  // The stream a queued delay holds, and whether its callback is still sleeping.
  cudaStream_t delayed_stream = nullptr;
  std::shared_ptr<std::atomic<bool>> delay_holding;
  std::size_t submissions_during_delay = 0;
  std::vector<status_fault::copy_batch_stream_activity> copy_batches;
  std::vector<cudaStream_t> delay_dependent_streams;
  std::vector<cudaEvent_t> delay_dependent_events;
};
thread_local std::optional<thread_fault> armed_fault;
thread_local std::optional<sirius::test::cuda_transfer_observation> observed_transfers;
thread_local cucascade::memory::fixed_size_host_memory_resource const* observed_resource = nullptr;
thread_local std::size_t initial_host_bytes                                              = 0;

// A thread other than the arming one sees no fault, which reads as consumed.
thread_fault const* calling_thread_fault() noexcept
{
  return armed_fault ? &*armed_fault : nullptr;
}

thread_fault const* thread_fault_for(status_fault::operation op) noexcept
{
  return op == status_fault::acquire_stream ? nullptr : calling_thread_fault();
}

// Whether this thread's unconsumed fault selects @p operation on @p stream, including skipped calls
bool pending(int operation, cudaStream_t stream) noexcept
{
  return armed_fault && !armed_fault->consumed && armed_fault->operation == operation &&
         (armed_fault->matching_stream == nullptr || armed_fault->matching_stream == stream);
}

cudaError_t take_status(int operation, cudaStream_t stream = nullptr)
{
  if (!pending(operation, stream)) { return cudaSuccess; }
  if (armed_fault->skip != 0) {
    --armed_fault->skip;
    return cudaSuccess;
  }
  auto const status           = armed_fault->status;
  auto const delay            = armed_fault->delay;
  auto on_match               = std::move(armed_fault->on_match);
  armed_fault->consumed       = true;
  armed_fault->matched_stream = stream;
  if (on_match) { on_match(); }
  if (delay.count() != 0 && stream != nullptr) {
    struct held_delay {
      std::chrono::milliseconds duration;
      std::shared_ptr<std::atomic<bool>> holding;
    };
    auto holding      = std::make_shared<std::atomic<bool>>(true);
    auto payload      = std::make_unique<held_delay>(held_delay{delay, holding});
    auto const launch = cudaLaunchHostFunc(
      stream,
      [](void* value) {
        std::unique_ptr<held_delay> retained{static_cast<held_delay*>(value)};
        std::this_thread::sleep_for(retained->duration);
        retained->holding->store(false, std::memory_order_release);
      },
      payload.get());
    if (launch != cudaSuccess) { return launch; }
    (void)payload.release();
    if (armed_fault) {
      armed_fault->delayed_stream = stream;
      armed_fault->delay_holding  = std::move(holding);
    }
  }
  return status;
}

// Marks @p stream as holding work that no later synchronization has yet joined.
void record_submission(cudaStream_t stream)
{
  if (!armed_fault) { return; }
  if (armed_fault->delay_holding && stream != armed_fault->delayed_stream &&
      armed_fault->delay_holding->load(std::memory_order_acquire)) {
    ++armed_fault->submissions_during_delay;
  }
  auto& streams = armed_fault->streams;
  if (auto const found = std::ranges::find(streams, stream, &submitted_stream::stream);
      found != streams.end()) {
    found->joined = false;
    return;
  }
  streams.push_back({stream, false});
}

void record_join(cudaStream_t stream, cudaError_t status)
{
  if (!armed_fault) { return; }
  armed_fault->invalid_join |= status == cudaErrorInvalidResourceHandle;
  if (status != cudaSuccess) { return; }
  for (auto& submitted : armed_fault->streams) {
    if (submitted.stream == stream) { submitted.joined = true; }
  }
}

bool stream_depends_on_delay(thread_fault const& fault, cudaStream_t stream) noexcept
{
  return fault.delayed_stream != nullptr &&
         (stream == fault.delayed_stream ||
          std::ranges::find(fault.delay_dependent_streams, stream) !=
            fault.delay_dependent_streams.end());
}

void record_event_dependency(cudaEvent_t event, cudaStream_t stream)
{
  if (!armed_fault || armed_fault->delayed_stream == nullptr) { return; }
  auto& events = armed_fault->delay_dependent_events;
  if (stream_depends_on_delay(*armed_fault, stream)) {
    if (std::ranges::find(events, event) == events.end()) { events.push_back(event); }
  } else {
    std::erase(events, event);
  }
}

void record_wait_dependency(cudaStream_t stream, cudaEvent_t event)
{
  if (!armed_fault || armed_fault->delayed_stream == nullptr) { return; }
  auto const& events = armed_fault->delay_dependent_events;
  if (std::ranges::find(events, event) != events.end() &&
      !stream_depends_on_delay(*armed_fault, stream)) {
    armed_fault->delay_dependent_streams.push_back(stream);
  }
}

void record_copy_batch(cudaStream_t stream)
{
  if (!armed_fault) { return; }
  auto& entries = armed_fault->copy_batches;
  auto const found =
    std::ranges::find(entries, stream, &status_fault::copy_batch_stream_activity::stream);
  auto& entry = found != entries.end()
                  ? *found
                  : entries.emplace_back(status_fault::copy_batch_stream_activity{stream});
  if (!armed_fault->consumed) {
    ++entry.before_match;
  } else if (armed_fault->delay_holding && !stream_depends_on_delay(*armed_fault, stream) &&
             armed_fault->delay_holding->load(std::memory_order_acquire)) {
    ++entry.during_delay_unblocked;
  }
}

struct pool_access_fault {
  cudaMemPool_t pool;
  int accessor;
  std::size_t skip;
  cudaError_t status;
};
std::mutex pool_access_mutex;
std::optional<pool_access_fault> armed_pool_access;
bool pool_access_consumed = false;
}  // namespace

namespace sirius::test {
scoped_cuda_status_fault::scoped_cuda_status_fault(operation op,
                                                   cudaError_t status,
                                                   std::size_t skip,
                                                   cudaStream_t matching_stream,
                                                   std::chrono::milliseconds delay,
                                                   std::function<void()> on_match)
  : operation_(op)
{
  if (status == cudaSuccess && delay.count() == 0 && !on_match) {
    throw std::invalid_argument("CUDA fault must inject an error, delay, or callback");
  }
  if (op == acquire_stream) {
    if (matching_stream != nullptr || delay.count() != 0 || on_match) {
      throw std::invalid_argument(
        "CUDA stream acquisition fault only accepts an error and a skip count");
    }
    acquisition_skip.store(skip);
    auto expected = cudaSuccess;
    if (!acquisition_status.compare_exchange_strong(expected, status)) {
      throw std::logic_error("a CUDA stream acquisition fault is already armed");
    }
    return;
  }
  if (armed_fault) { throw std::logic_error("a CUDA status fault is already armed"); }
  armed_fault.emplace(thread_fault{.operation       = op,
                                   .status          = status,
                                   .skip            = skip,
                                   .matching_stream = matching_stream,
                                   .delay           = delay,
                                   .on_match        = std::move(on_match)});
}
scoped_cuda_status_fault::~scoped_cuda_status_fault()
{
  if (operation_ == acquire_stream) {
    acquisition_status.store(cudaSuccess);
  } else {
    armed_fault.reset();
  }
}
void scoped_cuda_status_fault::rearm(operation op,
                                     cudaError_t status,
                                     std::size_t skip,
                                     cudaStream_t matching_stream,
                                     std::chrono::milliseconds delay,
                                     std::function<void()> on_match)
{
  if (operation_ == acquire_stream || op == acquire_stream) {
    throw std::invalid_argument("CUDA stream acquisition faults cannot be rearmed");
  }
  if (status == cudaSuccess && delay.count() == 0 && !on_match) {
    throw std::invalid_argument("CUDA fault must inject an error, delay, or callback");
  }
  if (!armed_fault) { throw std::logic_error("no CUDA status fault is armed on this thread"); }
  operation_                   = op;
  armed_fault->operation       = op;
  armed_fault->status          = status;
  armed_fault->skip            = skip;
  armed_fault->matching_stream = matching_stream;
  armed_fault->delay           = delay;
  armed_fault->on_match        = std::move(on_match);
  armed_fault->consumed        = false;
  armed_fault->matched_stream  = nullptr;
}
bool scoped_cuda_status_fault::consumed() const noexcept
{
  if (operation_ == acquire_stream) { return acquisition_status.load() == cudaSuccess; }
  auto const* fault = calling_thread_fault();
  return fault == nullptr || fault->consumed;
}
cudaStream_t scoped_cuda_status_fault::matched_stream() const noexcept
{
  auto const* fault = operation_ == acquire_stream ? nullptr : calling_thread_fault();
  return fault == nullptr ? nullptr : fault->matched_stream;
}
std::size_t scoped_cuda_status_fault::observed_stream_count() const noexcept
{
  auto const* fault = thread_fault_for(operation_);
  return fault == nullptr ? 0 : fault->streams.size();
}
bool scoped_cuda_status_fault::all_submitted_streams_joined() const noexcept
{
  auto const* fault = thread_fault_for(operation_);
  return fault == nullptr || std::ranges::all_of(fault->streams, &submitted_stream::joined);
}
std::size_t scoped_cuda_status_fault::submissions_during_delay() const noexcept
{
  auto const* fault = thread_fault_for(operation_);
  return fault == nullptr ? 0 : fault->submissions_during_delay;
}
cudaStream_t scoped_cuda_status_fault::delayed_stream() const noexcept
{
  auto const* fault = thread_fault_for(operation_);
  return fault == nullptr ? nullptr : fault->delayed_stream;
}
std::vector<scoped_cuda_status_fault::copy_batch_stream_activity>
scoped_cuda_status_fault::copy_batch_activity() const
{
  auto const* fault = thread_fault_for(operation_);
  return fault == nullptr ? std::vector<copy_batch_stream_activity>{} : fault->copy_batches;
}
bool scoped_cuda_status_fault::invalid_join() const noexcept
{
  auto const* fault = thread_fault_for(operation_);
  return fault != nullptr && fault->invalid_join;
}

scoped_cuda_transfer_observer::scoped_cuda_transfer_observer(
  cucascade::memory::fixed_size_host_memory_resource const& staging_resource)
{
  if (observed_transfers) { throw std::logic_error("a CUDA transfer observer is already active"); }
  observed_transfers.emplace();
  observed_resource  = &staging_resource;
  initial_host_bytes = staging_resource.get_total_allocated_bytes();
}

scoped_cuda_transfer_observer::~scoped_cuda_transfer_observer()
{
  observed_resource = nullptr;
  observed_transfers.reset();
}

cuda_transfer_observation scoped_cuda_transfer_observer::snapshot() const noexcept
{
  return *observed_transfers;
}

scoped_pool_access_fault::scoped_pool_access_fault(cudaMemPool_t pool,
                                                   int accessor,
                                                   std::size_t skip,
                                                   cudaError_t status)
{
  std::scoped_lock lock(pool_access_mutex);
  REQUIRE_FALSE(armed_pool_access.has_value());
  armed_pool_access    = pool_access_fault{pool, accessor, skip, status};
  pool_access_consumed = false;
}
scoped_pool_access_fault::~scoped_pool_access_fault()
{
  std::scoped_lock lock(pool_access_mutex);
  armed_pool_access.reset();
}
bool scoped_pool_access_fault::consumed() const
{
  std::scoped_lock lock(pool_access_mutex);
  return pool_access_consumed;
}
}  // namespace sirius::test

extern "C" cudaError_t __real_cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int);
extern "C" cudaError_t __real_cudaDeviceSynchronize();
extern "C" cudaError_t __real_cudaSetDevice(int);
extern "C" cudaError_t __real_cudaEventSynchronize(cudaEvent_t);
extern "C" cudaError_t __real_cudaMemPoolGetAccess(cudaMemAccessFlags*,
                                                   cudaMemPool_t,
                                                   cudaMemLocation*);

extern "C" cudaError_t __wrap_cudaStreamWaitEvent(cudaStream_t stream,
                                                  cudaEvent_t event,
                                                  unsigned int flags)
{
  if (auto status = take_status(sirius::test::scoped_cuda_status_fault::wait_event, stream);
      status != cudaSuccess)
    return status;
  auto const status = __real_cudaStreamWaitEvent(stream, event, flags);
  if (status == cudaSuccess) { record_wait_dependency(stream, event); }
  return status;
}

extern "C" cudaError_t __wrap_cudaDeviceSynchronize()
{
  if (auto status = take_status(sirius::test::scoped_cuda_status_fault::synchronize_device);
      status != cudaSuccess)
    return status;
  return __real_cudaDeviceSynchronize();
}

extern "C" cudaError_t __wrap_cudaSetDevice(int device)
{
  if (auto status = take_status(sirius::test::scoped_cuda_status_fault::select_device);
      status != cudaSuccess)
    return status;
  return __real_cudaSetDevice(device);
}

extern "C" cudaError_t __wrap_cudaEventSynchronize(cudaEvent_t event)
{
  auto const status = __real_cudaEventSynchronize(event);
  if (status != cudaSuccess) return status;
  return take_status(sirius::test::scoped_cuda_status_fault::synchronize_event);
}

extern "C" cudaError_t __wrap_cudaMemPoolGetAccess(cudaMemAccessFlags* flags,
                                                   cudaMemPool_t pool,
                                                   cudaMemLocation* location)
{
  {
    std::scoped_lock lock(pool_access_mutex);
    auto& fault = armed_pool_access;
    if (fault && pool == fault->pool && location && location->id == fault->accessor) {
      if (fault->skip == 0) {
        auto const status = fault->status;
        fault.reset();
        pool_access_consumed = true;
        return status;
      }
      --fault->skip;
    }
  }
  return __real_cudaMemPoolGetAccess(flags, pool, location);
}

extern "C" CUresult __real_cuLaunchKernel(CUfunction,
                                          unsigned int,
                                          unsigned int,
                                          unsigned int,
                                          unsigned int,
                                          unsigned int,
                                          unsigned int,
                                          unsigned int,
                                          CUstream,
                                          void**,
                                          void**);

extern "C" CUresult __wrap_cuLaunchKernel(CUfunction function,
                                          unsigned int grid_x,
                                          unsigned int grid_y,
                                          unsigned int grid_z,
                                          unsigned int block_x,
                                          unsigned int block_y,
                                          unsigned int block_z,
                                          unsigned int shared_bytes,
                                          CUstream stream,
                                          void** parameters,
                                          void** extra)
{
  if (auto const status = take_status(sirius::test::scoped_cuda_status_fault::launch_kernel,
                                      reinterpret_cast<cudaStream_t>(stream));
      status != cudaSuccess) {
    return static_cast<CUresult>(status);
  }
  auto const observe = armed_fault && armed_fault->operation == status_fault::launch_kernel;
  if (observe) { armed_fault->streams.reserve(armed_fault->streams.size() + 1); }
  auto const result = __real_cuLaunchKernel(function,
                                            grid_x,
                                            grid_y,
                                            grid_z,
                                            block_x,
                                            block_y,
                                            block_z,
                                            shared_bytes,
                                            stream,
                                            parameters,
                                            extra);
  if (result == CUDA_SUCCESS && observe) {
    record_submission(reinterpret_cast<cudaStream_t>(stream));
  }
  return result;
}

extern "C" cudaError_t __real_cudaMemcpyAsync(
  void*, void const*, std::size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t);
extern "C" cudaError_t __real_cudaStreamQuery(cudaStream_t);
extern "C" cudaError_t __real_cudaMemcpyPeerAsync(
  void*, int, void const*, int, std::size_t, cudaStream_t);
extern "C" cudaError_t __real_cudaEventRecord(cudaEvent_t, cudaStream_t);
extern "C" cudaError_t __real_cudaEventCreateWithFlags(cudaEvent_t*, unsigned int);

extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* destination,
                                              void const* source,
                                              std::size_t bytes,
                                              cudaMemcpyKind kind,
                                              cudaStream_t stream)
{
  int const operation =
    kind == cudaMemcpyDeviceToHost   ? sirius::test::scoped_cuda_status_fault::copy_device_to_host
    : kind == cudaMemcpyHostToDevice ? sirius::test::scoped_cuda_status_fault::copy_host_to_device
                                     : 0;
  if (operation != 0) {
    if (auto const status = take_status(operation, stream); status != cudaSuccess) {
      return status;
    }
  }
  return __real_cudaMemcpyAsync(destination, source, bytes, kind, stream);
}

extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream)
{
  // Completion faults report an error only after the real work has retired. Enqueue faults above
  // exercise cleanup joining accepted work.
  if (observed_transfers) {
    ++observed_transfers->synchronizations;
    if (observed_resource->get_total_allocated_bytes() > initial_host_bytes) {
      ++observed_transfers->synchronizations_with_staging;
    }
  }
  // An unjoined failure skips the real wait, so cleanup must still join the stream's work.
  if (auto const injected =
        take_status(sirius::test::scoped_cuda_status_fault::synchronize_stream_unjoined, stream);
      injected != cudaSuccess) {
    record_submission(stream);
    return injected;
  }
  auto const real_status = __real_cudaStreamSynchronize(stream);
  record_join(stream, real_status);
  if (real_status != cudaSuccess) { return real_status; }
  return take_status(sirius::test::scoped_cuda_status_fault::synchronize_stream, stream);
}

// A caller that waits only for a busy stream must still make every wait the fault counts.
extern "C" cudaError_t __wrap_cudaStreamQuery(cudaStream_t stream)
{
  if (stream != nullptr &&
      pending(sirius::test::scoped_cuda_status_fault::synchronize_stream, stream) &&
      armed_fault->matching_stream == stream) {
    return cudaErrorNotReady;
  }
  return __real_cudaStreamQuery(stream);
}

extern "C" cudaError_t __wrap_cudaMemcpyPeerAsync(void* dst,
                                                  int dst_device,
                                                  void const* src,
                                                  int src_device,
                                                  std::size_t bytes,
                                                  cudaStream_t stream)
{
  auto const injected = take_status(sirius::test::scoped_cuda_status_fault::copy_peer, stream);
  record_submission(stream);
  if (injected != cudaSuccess) { return injected; }
  return __real_cudaMemcpyPeerAsync(dst, dst_device, src, src_device, bytes, stream);
}

extern "C" cudaError_t __wrap_cudaEventRecord(cudaEvent_t event, cudaStream_t stream)
{
  auto const injected = take_status(sirius::test::scoped_cuda_status_fault::record_event, stream);
  record_submission(stream);
  if (injected != cudaSuccess) { return injected; }
  auto const status = __real_cudaEventRecord(event, stream);
  if (status == cudaSuccess) { record_event_dependency(event, stream); }
  return status;
}

extern "C" cudaError_t __wrap_cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int flags)
{
  auto const injected = take_status(sirius::test::scoped_cuda_status_fault::create_event);
  if (injected != cudaSuccess) { return injected; }
  return __real_cudaEventCreateWithFlags(event, flags);
}

// Wrap the Sirius call boundary: libcudf's internal runtime calls cannot be link-wrapped here.
extern "C" cudaError_t __real__ZNK6sirius4cuda17device_copy_batch7enqueueEN4cuda3__410stream_refE(
  sirius::cuda::device_copy_batch const*, ::cuda::stream_ref);
extern "C" cudaError_t __wrap__ZNK6sirius4cuda17device_copy_batch7enqueueEN4cuda3__410stream_refE(
  sirius::cuda::device_copy_batch const* batch, ::cuda::stream_ref stream)
{
  auto const injected =
    take_status(sirius::test::scoped_cuda_status_fault::enqueue_copy_batch, stream.get());
  record_submission(stream.get());
  if (injected != cudaSuccess) { return injected; }
  auto const status =
    __real__ZNK6sirius4cuda17device_copy_batch7enqueueEN4cuda3__410stream_refE(batch, stream);
  if (status == cudaSuccess && batch != nullptr && !batch->empty()) {
    record_copy_batch(stream.get());
  }
  return status;
}

#if CUDART_VERSION >= 12080
#if CUDART_VERSION >= 13000
extern "C" cudaError_t __real_cudaMemcpyBatchAsync(void* const*,
                                                   void const* const*,
                                                   std::size_t const*,
                                                   std::size_t,
                                                   cudaMemcpyAttributes*,
                                                   std::size_t*,
                                                   std::size_t,
                                                   cudaStream_t);

extern "C" cudaError_t __wrap_cudaMemcpyBatchAsync(void* const* destinations,
                                                   void const* const* sources,
                                                   std::size_t const* sizes,
                                                   std::size_t count,
                                                   cudaMemcpyAttributes* attributes,
                                                   std::size_t* attribute_indices,
                                                   std::size_t attribute_count,
                                                   cudaStream_t stream)
#else
extern "C" cudaError_t __real_cudaMemcpyBatchAsync(void**,
                                                   void**,
                                                   std::size_t*,
                                                   std::size_t,
                                                   cudaMemcpyAttributes*,
                                                   std::size_t*,
                                                   std::size_t,
                                                   std::size_t*,
                                                   cudaStream_t);

extern "C" cudaError_t __wrap_cudaMemcpyBatchAsync(void** destinations,
                                                   void** sources,
                                                   std::size_t* sizes,
                                                   std::size_t count,
                                                   cudaMemcpyAttributes* attributes,
                                                   std::size_t* attribute_indices,
                                                   std::size_t attribute_count,
                                                   std::size_t* failed_index,
                                                   cudaStream_t stream)
#endif
{
  if (observed_transfers) { ++observed_transfers->batch_submissions; }
  auto const injected_status =
    take_status(sirius::test::scoped_cuda_status_fault::copy_batch, stream);
  if (injected_status != cudaSuccess) {
    // Accept a real prefix before reporting the later failure, so cleanup must join submitted work.
    if (count < 2 || attribute_count != 1 || attribute_indices[0] != 0) {
      return cudaErrorInvalidValue;
    }
    auto const status = __real_cudaMemcpyBatchAsync(destinations,
                                                    sources,
                                                    sizes,
                                                    1,
                                                    attributes,
                                                    attribute_indices,
                                                    attribute_count,
#if CUDART_VERSION < 13000
                                                    failed_index,
#endif
                                                    stream);
    if (status != cudaSuccess) { return status; }
    if (observed_transfers) { ++observed_transfers->partial_batch_submissions; }
    return injected_status;
  }
  return __real_cudaMemcpyBatchAsync(destinations,
                                     sources,
                                     sizes,
                                     count,
                                     attributes,
                                     attribute_indices,
                                     attribute_count,
#if CUDART_VERSION < 13000
                                     failed_index,
#endif
                                     stream);
}
#endif

// Wrap the out-of-line cuCascade acquisition boundary. RMM's constructor lives
// in a shared library, so wrapping CUDA creation in this executable would not
// intercept its calls. The wrapper produces the same typed RMM exception as
// GROW failure, and never changes production code or the real CUDA context.
using stream_pool = cucascade::memory::exclusive_stream_pool;
extern "C" cucascade::memory::borrowed_stream
real_stream_acquire(stream_pool*, stream_pool::stream_acquire_policy) asm(
  "__real__ZN9cucascade6memory21exclusive_stream_pool14acquire_streamENS1_21stream_acquire_"
  "policyE");
extern "C" cucascade::memory::borrowed_stream
wrap_stream_acquire(stream_pool*, stream_pool::stream_acquire_policy) asm(
  "__wrap__ZN9cucascade6memory21exclusive_stream_pool14acquire_streamENS1_21stream_acquire_"
  "policyE");
extern "C" cucascade::memory::borrowed_stream wrap_stream_acquire(
  stream_pool* pool, stream_pool::stream_acquire_policy policy)
{
  if (acquisition_status.load() != cudaSuccess) {
    auto left = acquisition_skip.load();
    while (left > 0 && !acquisition_skip.compare_exchange_weak(left, left - 1)) {}
    if (left == 0) {
      auto status = acquisition_status.exchange(cudaSuccess);
      RMM_CUDA_TRY(status);
    }
  }
  return real_stream_acquire(pool, policy);
}
