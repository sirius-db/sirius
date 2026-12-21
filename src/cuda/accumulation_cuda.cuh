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

/**
 * @file accumulation_cuda.cuh
 * @brief CUDA runtime status, device-guard, and event helpers shared by dynamic-filter
 *        accumulation.
 *
 * Module interactions:
 * - Included by @c sirius_dynamic_bloom_filter.cu (per-GPU Bloom filter accumulation in
 *   @c accumulated_bloom_builder) and @c union_transfer.cu (multi-GPU bitwise-OR exchange in
 *   @c sirius::op::detail::unite).
 * - Converts failing CUDA runtime status codes into @c accumulation_cuda_error (declared in
 *   @c accumulated_bloom_builder.hpp) via @c check_cuda.
 * - Provides @c scoped_device_noexcept (non-throwing, for destructors and failure-cleanup paths)
 *   and @c scoped_device (checked, throwing @c accumulation_cuda_error on failure), and wraps
 *   @c cucascade::cuda::cuda_event via @c make_event_on and @c device_event so multi-GPU events are
 *   created and destroyed with their owning GPU current.
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cucascade/cuda/event.hpp>
#include <op/dynamic_filter/detail/accumulated_bloom_builder.hpp>

#include <cassert>
#include <optional>
#include <utility>

namespace sirius::op::detail {

/**
 * @brief Checks a CUDA runtime status and throws @c accumulation_cuda_error on failure
 *
 * Returns immediately when @p status is @c cudaSuccess. Otherwise clears the calling thread's
 * sticky CUDA error via @c cudaGetLastError and throws @c accumulation_cuda_error carrying
 * @p status, @p kernel_launch, and @p call.
 *
 * @throw accumulation_cuda_error if @p status is not @c cudaSuccess
 *
 * @param[in] status        CUDA status returned by a runtime call or launch error check
 * @param[in] call          Name of the CUDA call included in the error message
 * @param[in] kernel_launch Whether @p status came from a CUDA kernel launch (used by
 *                          @c accumulation_cuda_error to identify retryable launch failures)
 */
inline void check_cuda(cudaError_t status, char const* call, bool kernel_launch = false)
{
  if (status == cudaSuccess) { return; }
  (void)cudaGetLastError();
  throw accumulation_cuda_error{status, kernel_launch, call};
}

/**
 * @brief RAII guard that switches the current CUDA device without throwing
 *
 * Records any CUDA runtime failure in @c status instead of throwing. This keeps destructors (such
 * as @c ~device_event and workspace cleanup in @c union_transfer.cu) and stack-unwinding paths
 * @c noexcept even when a sticky CUDA error is already active.
 */
class scoped_device_noexcept {
 public:
  /**
   * @brief Queries the current CUDA device and switches to @p device if it differs
   *
   * If querying the current device or switching to @p device fails, the failing @c cudaError_t is
   * stored in @c status and the destructor will not attempt to restore the previous device.
   *
   * @param[in] device Target CUDA device ID to select for the lifetime of this guard
   */
  explicit scoped_device_noexcept(int device) noexcept
  {
    _status = cudaGetDevice(&_previous);
    if (_status == cudaSuccess && _previous != device) {
      _status = cudaSetDevice(device);
      if (_status == cudaSuccess) { _switched = true; }
    }
  }

  /**
   * @brief Restores the previous CUDA device if construction switched devices
   */
  ~scoped_device_noexcept() noexcept
  {
    if (_switched) { (void)cudaSetDevice(_previous); }
  }

  /**
   * @brief Returns the CUDA status of querying or switching to the target device
   *
   * @return @c cudaSuccess if the target device is current, or the failing @c cudaError_t from
   *         @c cudaGetDevice or @c cudaSetDevice
   */
  [[nodiscard]] cudaError_t status() const noexcept { return _status; }

  scoped_device_noexcept(scoped_device_noexcept const&)            = delete;
  scoped_device_noexcept& operator=(scoped_device_noexcept const&) = delete;

 private:
  int _previous       = 0;            ///< CUDA device ID active before construction
  bool _switched      = false;        ///< Whether @c cudaSetDevice switched to a new device
  cudaError_t _status = cudaSuccess;  ///< Status of querying or switching devices on construction
};

/**
 * @brief RAII guard that switches the current CUDA device and checks the switch status
 *
 * Throws @c accumulation_cuda_error if querying or switching to @p device fails, while restoring
 * the previous device non-throwingly on destruction. Unlike @c rmm::cuda_set_device_raii (which
 * discards @c cudaSetDevice failures in release builds), this prevents subsequent device-dependent
 * CUDA calls from silently targeting the wrong GPU.
 */
class scoped_device {
 public:
  /**
   * @brief Selects @p device and throws @c accumulation_cuda_error if switching fails
   *
   * @throw accumulation_cuda_error if querying or selecting @p device fails
   *
   * @param[in] device Target CUDA device ID to select for the lifetime of this guard
   * @param[in] call   Context string included in @c accumulation_cuda_error on failure
   */
  scoped_device(int device, char const* call) : _guard{device}
  {
    check_cuda(_guard.status(), call);
  }

  scoped_device(scoped_device const&)            = delete;
  scoped_device& operator=(scoped_device const&) = delete;

 private:
  scoped_device_noexcept _guard;  ///< Underlying non-throwing device guard
};

/**
 * @brief Creates a timing-disabled @c cucascade::cuda::cuda_event on @p device, restoring the
 *        previous current CUDA device before returning
 *
 * @throw accumulation_cuda_error if selecting @p device fails
 * @throw cucascade::cuda_error if creating the CUDA event on @p device fails
 *
 * @param[in] device CUDA device ID on which to create the event
 * @return Newly created timing-disabled @c cucascade::cuda::cuda_event bound to @p device
 */
[[nodiscard]] inline cucascade::cuda::cuda_event make_event_on(int device)
{
  scoped_device guard{device, "cudaSetDevice(event)"};
  return cucascade::cuda::cuda_event{};
}

/**
 * @brief Move-only wrapper around @c cucascade::cuda::cuda_event that binds creation and
 *        destruction to its owning GPU
 *
 * Uses @c make_event_on during construction and @c scoped_device_noexcept during destruction so
 * the underlying @c cudaEvent_t is always created and destroyed with its owning CUDA device
 * current, including when destroyed from another GPU's context or during stack unwinding.
 */
class device_event {
 public:
  /**
   * @brief Creates a timing-disabled CUDA event owned by @p device
   *
   * @throw accumulation_cuda_error if selecting @p device fails
   * @throw cucascade::cuda_error if creating the CUDA event on @p device fails
   *
   * @param[in] device CUDA device ID that owns the created event
   */
  explicit device_event(int device) : _device{device}, _event{make_event_on(device)} {}

  /**
   * @brief Destroys the owned @c cucascade::cuda::cuda_event with its owning GPU selected
   *
   * Skips switching CUDA devices if this @c device_event has been moved from.
   */
  ~device_event() noexcept
  {
    if (!_event) { return; }
    scoped_device_noexcept guard{_device};
    _event.reset();
  }

  device_event(device_event const&)            = delete;
  device_event& operator=(device_event const&) = delete;

  /**
   * @brief Transfers event ownership from @p other and disengages @p other
   *
   * Resets @p other so its destructor does not switch CUDA devices.
   *
   * @param[in,out] other Source @c device_event whose owned event is moved out
   */
  device_event(device_event&& other) noexcept
    : _device{other._device}, _event{std::move(other._event)}
  {
    other._event.reset();
  }

  device_event& operator=(device_event&&) noexcept = delete;

  /**
   * @brief Returns the underlying @c cudaEvent_t handle
   *
   * @pre This @c device_event has not been moved from
   *
   * @return Raw @c cudaEvent_t handle owned by this @c device_event
   */
  [[nodiscard]] cudaEvent_t get() const noexcept
  {
    assert(_event.has_value());
    return _event->get();
  }

 private:
  int _device;                                        ///< CUDA device ID owning @c _event
  std::optional<cucascade::cuda::cuda_event> _event;  ///< Owned event; disengaged after move
};

}  // namespace sirius::op::detail
