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

#include "cuda/concat_column_ops.hpp"

#include <cuda_runtime.h>

namespace sirius::cuda {
namespace {

constexpr unsigned block_size = 256;
constexpr unsigned word_bits  = sizeof(cudf::bitmask_type) * 8;

template <typename Output, typename Input>
__global__ void append_offsets_kernel(Output* output,
                                      Input const* input,
                                      unsigned rows,
                                      std::int64_t character_offset)
{
  auto const row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < rows) { output[row] = static_cast<Output>(input[row] + character_offset); }
}

template <typename Output>
void launch_offsets(Output* output,
                    void const* input,
                    cudf::type_id input_type,
                    unsigned rows,
                    std::int64_t character_offset,
                    ::cuda::stream_ref stream)
{
  auto const blocks = (rows + block_size - 1) / block_size;
  if (input_type == cudf::type_id::INT64) {
    append_offsets_kernel<<<blocks, block_size, 0, stream.get()>>>(
      output, static_cast<std::int64_t const*>(input), rows, character_offset);
  } else {
    append_offsets_kernel<<<blocks, block_size, 0, stream.get()>>>(
      output, static_cast<std::int32_t const*>(input), rows, character_offset);
  }
}

__device__ cudf::bitmask_type validity_bits(cudf::bitmask_type const* input,
                                            unsigned begin,
                                            unsigned end,
                                            unsigned word_begin)
{
  auto const lo    = max(begin, word_begin);
  auto const count = min(end, word_begin + word_bits) - lo;
  auto const start = lo - begin;
  auto const shift = start % word_bits;
  auto const bits =
    count == word_bits ? ~cudf::bitmask_type{0} : (cudf::bitmask_type{1} << count) - 1;
  auto value = bits;
  if (input != nullptr) {
    auto const index = start / word_bits;
    value            = input[index] >> shift;
    if (shift + count > word_bits) { value |= input[index + 1] << (word_bits - shift); }
  }
  return (value & bits) << (lo - word_begin);
}

__global__ void append_validity_kernel(cudf::bitmask_type* output,
                                       cudf::bitmask_type const* input,
                                       unsigned begin,
                                       unsigned end)
{
  auto const word       = begin / word_bits + blockIdx.x * blockDim.x + threadIdx.x;
  auto const word_begin = word * word_bits;
  if (word_begin < end) { output[word] |= validity_bits(input, begin, end, word_begin); }
}

template <typename Offset>
__global__ void copy_segments_kernel(char* data,
                                     Offset* offsets,
                                     cudf::bitmask_type* validity,
                                     __grid_constant__ concat_segment_group const group)
{
  auto const& segment = group.segments[blockIdx.y];
  auto const lane     = blockIdx.x * blockDim.x + threadIdx.x;
  auto const stride   = gridDim.x * blockDim.x;
  for (auto byte = static_cast<std::size_t>(lane); byte < segment.data_bytes; byte += stride) {
    data[segment.output_byte + byte] = segment.data[byte];
  }
  if (offsets != nullptr) {
    auto const count = segment.rows + static_cast<unsigned>(segment.includes_trailing_offset);
    for (auto row = lane; row < count; row += stride) {
      auto const offset = segment.wide_offsets
                            ? static_cast<std::int64_t const*>(segment.offsets)[row]
                            : static_cast<std::int32_t const*>(segment.offsets)[row];
      offsets[segment.output_row + row] =
        static_cast<Offset>(offset + static_cast<std::int64_t>(segment.output_byte));
    }
  }
  if (validity != nullptr) {
    auto const begin     = segment.output_row;
    auto const end       = begin + segment.rows;
    auto const last_word = (end - 1) / word_bits;
    for (auto word = begin / word_bits + lane; word <= last_word; word += stride) {
      auto const word_begin = word * word_bits;
      auto const bits       = validity_bits(segment.validity, begin, end, word_begin);
      if (word_begin >= begin && word_begin + word_bits <= end) {
        validity[word] = bits;
      } else {
        // Adjacent segments can share an output word at an unaligned row boundary.
        atomicOr(validity + word, bits);
      }
    }
  }
}

}  // namespace

cudaError_t append_string_offsets(void* output,
                                  cudf::type_id output_type,
                                  void const* input,
                                  cudf::type_id input_type,
                                  cudf::size_type num_offsets,
                                  std::int64_t character_offset,
                                  ::cuda::stream_ref stream)
{
  if (num_offsets == 0) { return cudaSuccess; }
  if (output_type == cudf::type_id::INT64) {
    launch_offsets(static_cast<std::int64_t*>(output),
                   input,
                   input_type,
                   static_cast<unsigned>(num_offsets),
                   character_offset,
                   stream);
  } else {
    launch_offsets(static_cast<std::int32_t*>(output),
                   input,
                   input_type,
                   static_cast<unsigned>(num_offsets),
                   character_offset,
                   stream);
  }
  return cudaGetLastError();
}

cudaError_t append_concat_validity(cudf::bitmask_type* output,
                                   cudf::bitmask_type const* input,
                                   cudf::size_type output_row,
                                   cudf::size_type rows,
                                   ::cuda::stream_ref stream)
{
  if (rows == 0) { return cudaSuccess; }
  auto const begin  = static_cast<unsigned>(output_row);
  auto const end    = begin + static_cast<unsigned>(rows);
  auto const words  = (end - 1) / word_bits - begin / word_bits + 1;
  auto const blocks = (words + block_size - 1) / block_size;
  append_validity_kernel<<<blocks, block_size, 0, stream.get()>>>(output, input, begin, end);
  return cudaGetLastError();
}

cudaError_t copy_concat_segments(char* data,
                                 void* offsets,
                                 bool wide_offsets,
                                 cudf::bitmask_type* validity,
                                 concat_segment_group const& group,
                                 ::cuda::stream_ref stream)
{
  dim3 const grid{4, group.count};
  if (wide_offsets) {
    copy_segments_kernel<<<grid, block_size, 0, stream.get()>>>(
      data, static_cast<std::int64_t*>(offsets), validity, group);
  } else {
    copy_segments_kernel<<<grid, block_size, 0, stream.get()>>>(
      data, static_cast<std::int32_t*>(offsets), validity, group);
  }
  return cudaGetLastError();
}

}  // namespace sirius::cuda
