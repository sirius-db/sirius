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

#include <cuda/stream_ref>

#include <cstddef>
#include <vector>

namespace sirius::cuda {

/**
 * @brief Device-to-device copies of many small buffers, enqueued as a few kernel launches.
 *
 * Each launch carries its copies in its parameters, so enqueueing allocates nothing and uploads
 * nothing; a run of small copies costs one launch per kMaxCopiesPerLaunch instead of one memcpy
 * call each. Copies of kLargeCopyBytes or more are bandwidth-bound and go to cudaMemcpyAsync,
 * since the kernel gives each copy a single block.
 */
class device_scatter_copy {
 public:
  static constexpr std::size_t kLargeCopyBytes = 64 * 1024;

  /// Append a copy of @p bytes from device memory @p src to device memory @p dst.
  void add(void* dst, void const* src, std::size_t bytes);

  [[nodiscard]] bool empty() const noexcept { return _copies.empty() && _large.empty(); }

  /// Enqueue every accumulated copy on @p stream. Does not clear.
  void enqueue(::cuda::stream_ref stream) const;

  void clear() noexcept
  {
    _copies.clear();
    _large.clear();
  }

  struct copy {
    void* dst;
    void const* src;
    std::size_t bytes;
  };

 private:
  std::vector<copy> _copies;
  std::vector<copy> _large;
};

}  // namespace sirius::cuda
