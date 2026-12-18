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

#include "cuda/scan/validity_overlay.cuh"

#include <cudf/utilities/error.hpp>

#include <rmm/detail/error.hpp>
#include <rmm/device_uvector.hpp>

#include <cuda/cmath>
#include <cuda/memory_resource>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace sirius::cuda::scan {

namespace {

constexpr uint32_t OVERLAY_BLOCK_DIM = 256;
constexpr uint32_t WORD_BITS         = 32;

struct validity_segment {
  uint8_t const* src;
  uint32_t row_offset;
  uint32_t row_count;
};

/// Bits `[first, first + count)` of @p src, in the low @p count bits (1 <= count <= 32).
/// Reads bytes one at a time: segment bytes have no alignment guarantee.
__device__ uint32_t read_bits(uint8_t const* src, uint32_t first, uint32_t count)
{
  auto const byte    = first / 8;
  auto const shift   = first % 8;
  auto const n_bytes = (shift + count + 7) / 8;
  uint64_t v         = 0;
  for (uint32_t i = 0; i < n_bytes; ++i) {
    v |= uint64_t{src[byte + i]} << (8 * i);
  }
  v >>= shift;
  return static_cast<uint32_t>(count == WORD_BITS ? v : v & ((uint64_t{1} << count) - 1));
}

/// One block per segment; each thread owns mask words of the segment's row range.
/// A word the segment fills is stored; a word it shares with a neighbouring segment
/// clears and then sets only the segment's bits, so concurrent neighbours compose.
__global__ void overlay_validity_kernel(validity_segment const* segments, cudf::bitmask_type* mask)
{
  auto const seg        = segments[blockIdx.x];
  auto const begin      = seg.row_offset;
  auto const end        = seg.row_offset + seg.row_count;
  auto const first_word = begin / WORD_BITS;
  auto const last_word  = (end - 1) / WORD_BITS;
  for (auto w = first_word + threadIdx.x; w <= last_word; w += blockDim.x) {
    auto const word_begin = w * WORD_BITS;
    auto const lo         = max(begin, word_begin);
    auto const hi         = min(end, word_begin + WORD_BITS);
    auto const count      = hi - lo;
    auto const shift      = lo - word_begin;
    auto const bits       = read_bits(seg.src, lo - begin, count) << shift;
    if (count == WORD_BITS) {
      mask[w] = bits;
    } else {
      auto const own = ((1u << count) - 1) << shift;
      atomicAnd(&mask[w], ~own);
      atomicOr(&mask[w], bits);
    }
  }
}

}  // namespace

void overlay_validity_run(gpu_codec_run const& run,
                          cudf::bitmask_type* d_mask,
                          uint32_t total_rows,
                          char const* caller,
                          ::cuda::stream_ref stream,
                          ::cuda::mr::device_resource_ref mr)
{
  if (run.codec != duckdb::CompressionType::COMPRESSION_UNCOMPRESSED) {
    throw std::runtime_error(std::string{caller} +
                             ": viability invariant violated — validity codec " +
                             std::to_string(static_cast<int>(run.codec)) + " not implemented");
  }
  std::vector<validity_segment> h_segments;
  h_segments.reserve(run.segments.size());
  for (auto const& seg : run.segments) {
    if (seg.row_count == 0) continue;
    auto const bytes = ::cuda::ceil_div(seg.row_count, 8);
    if (seg.bytes_size < bytes) {
      throw std::runtime_error(std::string{caller} + ": validity segment bytes_size (" +
                               std::to_string(seg.bytes_size) + ") < required " +
                               std::to_string(bytes));
    }
    if (uint64_t{seg.row_offset} + seg.row_count > total_rows) {
      throw std::runtime_error(std::string{caller} + ": validity segment rows [" +
                               std::to_string(seg.row_offset) + ", " +
                               std::to_string(uint64_t{seg.row_offset} + seg.row_count) +
                               ") extend past total_rows " + std::to_string(total_rows));
    }
    h_segments.push_back({seg.d_bytes, seg.row_offset, seg.row_count});
  }
  if (h_segments.empty()) return;

  rmm::device_uvector<validity_segment> d_segments(h_segments.size(), stream, mr);
  RMM_CUDA_TRY(cudaMemcpyAsync(d_segments.data(),
                               h_segments.data(),
                               h_segments.size() * sizeof(validity_segment),
                               cudaMemcpyHostToDevice,
                               stream.get()));
  overlay_validity_kernel<<<static_cast<unsigned>(h_segments.size()),
                            OVERLAY_BLOCK_DIM,
                            0,
                            stream.get()>>>(d_segments.data(), d_mask);
  CUDF_CUDA_TRY(cudaGetLastError());
}

}  // namespace sirius::cuda::scan
