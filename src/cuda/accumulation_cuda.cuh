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
 * @brief CUDA status and event helpers shared by the build-filter accumulation sources:
 * `sirius_dynamic_bloom_filter.cu` and `union_transfer.cu`.
 */

#pragma once

#include <rmm/cuda_device.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/cuda/event.hpp>
#include <op/dynamic_filter/detail/accumulated_bloom_builder.hpp>

#include <cassert>
#include <optional>
#include <utility>

namespace sirius::op::detail {

/**
 * @brief Throws @c accumulation_cuda_error for a failed CUDA call after clearing the error.
 *
 * @param status The result of the CUDA call
 * @param call The name of the CUDA call, used in the error message
 * @param kernel_launch Whether `status` comes from a kernel launch
 */
inline void check_cuda(cudaError_t status, char const* call, bool kernel_launch = false)
{
  if (status == cudaSuccess) { return; }
  (void)cudaGetLastError();
  throw accumulation_cuda_error{status, kernel_launch, call};
}

/**
 * @brief Switches to @p device for the scope without throwing, so destructors remain `noexcept`
 * even if a sticky CUDA error is active during stack unwinding.
 */
class scoped_device_noexcept {
 public:
  explicit scoped_device_noexcept(int device) noexcept
  {
    _status = cudaGetDevice(&_previous);
    if (_status == cudaSuccess && _previous != device) {
      _status = cudaSetDevice(device);
      if (_status == cudaSuccess) { _switched = true; }
    }
  }

  ~scoped_device_noexcept() noexcept
  {
    if (_switched) { (void)cudaSetDevice(_previous); }
  }

  /// CUDA status of querying or switching to @p device (`cudaSuccess` when @p device is current).
  [[nodiscard]] cudaError_t status() const noexcept { return _status; }

  scoped_device_noexcept(scoped_device_noexcept const&)            = delete;
  scoped_device_noexcept& operator=(scoped_device_noexcept const&) = delete;

 private:
  int _previous       = 0;
  bool _switched      = false;
  cudaError_t _status = cudaSuccess;
};

/**
 * @brief Creates a timing-free event on @p device, restoring the current device afterwards.
 */
[[nodiscard]] inline cucascade::cuda::cuda_event make_event_on(int device)
{
  rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device}};
  return cucascade::cuda::cuda_event{};
}

/**
 * @brief A timing-free event that is created and destroyed with its GPU current.
 */
class device_event {
 public:
  explicit device_event(int device) : _device{device}, _event{make_event_on(device)} {}

  ~device_event() noexcept
  {
    if (!_event) { return; }
    scoped_device_noexcept guard{_device};
    _event.reset();
  }

  device_event(device_event const&)            = delete;
  device_event& operator=(device_event const&) = delete;
  device_event(device_event&& other) noexcept
    : _device{other._device}, _event{std::move(other._event)}
  {
    other._event.reset();
  }
  device_event& operator=(device_event&&) noexcept = delete;

  /**
   * @brief Returns the underlying CUDA event handle.
   *
   * @pre This event has not been moved from.
   */
  [[nodiscard]] cudaEvent_t get() const noexcept
  {
    assert(_event.has_value());
    return _event->get();
  }

 private:
  int _device;
  std::optional<cucascade::cuda::cuda_event> _event;
};

}  // namespace sirius::op::detail
