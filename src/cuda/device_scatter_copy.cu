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

#include "cuda/device_scatter_copy.hpp"

#include <cudf/utilities/error.hpp>

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace sirius::cuda {
namespace {

constexpr int kMaxCopiesPerLaunch = 64;
constexpr int kThreads            = 256;

struct copy_batch {
  device_scatter_copy::copy copies[kMaxCopiesPerLaunch];
};

// One block per copy; 16-byte words where both ends and the size allow it.
__global__ void scatter_copy_kernel(copy_batch const batch)
{
  auto const& c   = batch.copies[blockIdx.x];
  auto const dst  = reinterpret_cast<std::uintptr_t>(c.dst);
  auto const src  = reinterpret_cast<std::uintptr_t>(c.src);
  bool const wide = ((dst | src | c.bytes) & 15) == 0;
  if (wide) {
    auto* const d       = static_cast<uint4*>(c.dst);
    auto const* const s = static_cast<uint4 const*>(c.src);
    for (std::size_t i = threadIdx.x; i < c.bytes / 16; i += blockDim.x) {
      d[i] = s[i];
    }
  } else {
    auto* const d       = static_cast<unsigned char*>(c.dst);
    auto const* const s = static_cast<unsigned char const*>(c.src);
    for (std::size_t i = threadIdx.x; i < c.bytes; i += blockDim.x) {
      d[i] = s[i];
    }
  }
}

}  // namespace

void device_scatter_copy::add(void* dst, void const* src, std::size_t bytes)
{
  if (bytes == 0) { return; }
  if (bytes >= kLargeCopyBytes) {
    _large.push_back({dst, src, bytes});
  } else {
    _copies.push_back({dst, src, bytes});
  }
}

void device_scatter_copy::enqueue(::cuda::stream_ref stream) const
{
  for (auto const& c : _large) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(c.dst, c.src, c.bytes, cudaMemcpyDeviceToDevice, stream.get()));
  }
  for (std::size_t first = 0; first < _copies.size(); first += kMaxCopiesPerLaunch) {
    auto const n = std::min<std::size_t>(kMaxCopiesPerLaunch, _copies.size() - first);
    copy_batch batch{};
    std::copy_n(_copies.begin() + static_cast<std::ptrdiff_t>(first), n, batch.copies);
    scatter_copy_kernel<<<static_cast<unsigned>(n), kThreads, 0, stream.get()>>>(batch);
    CUDF_CUDA_TRY(cudaGetLastError());
  }
}

}  // namespace sirius::cuda
