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
 * @file scoped_cuda_device.hpp
 * @brief Non-throwing RAII guard for temporarily switching the calling thread's current CUDA
 *        device.
 *
 * Module interactions:
 * - Depends only on the CUDA runtime API (@c cuda_runtime_api.h) with no dependency on
 *   @c src/cuda/, so memory-layer components such as @c runtime_event_pool and CUDA helpers such
 *   as @c accumulation_cuda.cuh can share one implementation.
 */

#pragma once

#include <cuda_runtime_api.h>

namespace sirius::memory {

/**
 * @brief RAII guard that switches the current CUDA device without throwing.
 *
 * Records any CUDA runtime failure in @c status instead of throwing. This keeps destructors and
 * stack-unwinding paths @c noexcept even when a sticky CUDA error is already active. If restoring
 * the previous device fails in the destructor, clears the sticky CUDA error via
 * @c cudaGetLastError so subsequent CUDA checks are not poisoned.
 */
class scoped_device_noexcept {
 public:
  /**
   * @brief Queries the current CUDA device and switches to @p device if it differs.
   *
   * If querying the current device or switching to @p device fails, the failing @c cudaError_t is
   * stored in @c status and the destructor will not attempt to restore the previous device.
   *
   * @param[in] device Target CUDA device ID to select for the lifetime of this guard
   */
  explicit scoped_device_noexcept(int device) noexcept
  {
    status_ = ::cudaGetDevice(&previous_);
    if (status_ == cudaSuccess && previous_ != device) {
      status_ = ::cudaSetDevice(device);
      if (status_ == cudaSuccess) { switched_ = true; }
    }
  }

  /**
   * @brief Restores the previous CUDA device if construction switched devices.
   */
  ~scoped_device_noexcept() noexcept
  {
    if (switched_ && ::cudaSetDevice(previous_) != cudaSuccess) { (void)::cudaGetLastError(); }
  }

  /**
   * @brief Returns the CUDA status of querying or switching to the target device.
   *
   * @return @c cudaSuccess if the target device is current, or the failing @c cudaError_t from
   *         @c cudaGetDevice or @c cudaSetDevice
   */
  [[nodiscard]] cudaError_t status() const noexcept { return status_; }

  scoped_device_noexcept(scoped_device_noexcept const&)            = delete;
  scoped_device_noexcept& operator=(scoped_device_noexcept const&) = delete;

 private:
  int previous_{-1};                 ///< CUDA device ID active before construction
  bool switched_{false};             ///< Whether @c cudaSetDevice switched to a new device
  cudaError_t status_{cudaSuccess};  ///< Status of querying or switching devices on construction
};

}  // namespace sirius::memory
