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

#include <cudf/column/column.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/aligned.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/std/execution>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <type_traits>
#include <utility>

namespace sirius {

/// The byte buffer cuDF uses to own column data.
using column_data_buffer = typename decltype(cudf::column::contents::data)::element_type;

/// Typed storage that can be moved directly into a cuDF column.
template <typename T>
using typed_column_buffer =
  std::conditional_t<std::is_same_v<column_data_buffer, rmm::device_buffer>,
                     rmm::device_uvector<T>,
                     ::cuda::device_buffer<T>>;

template <typename T>
[[nodiscard]] typed_column_buffer<T> make_typed_column_buffer(std::size_t count,
                                                              ::cuda::stream_ref stream,
                                                              rmm::device_async_resource_ref mr)
{
  if constexpr (std::is_same_v<typed_column_buffer<T>, rmm::device_uvector<T>>) {
    return typed_column_buffer<T>(count, stream, mr);
  } else {
    return typed_column_buffer<T>(stream, mr, count, ::cuda::no_init);
  }
}

/// Allocate column bytes with RMM's alignment guarantee across cuDF buffer types.
template <typename Buffer = column_data_buffer>
[[nodiscard]] Buffer make_column_data_buffer(std::size_t bytes,
                                             ::cuda::stream_ref stream,
                                             rmm::device_async_resource_ref mr)
{
  if constexpr (std::is_same_v<Buffer, rmm::device_buffer>) {
    return Buffer(bytes, stream, mr);
  } else {
    return Buffer(
      stream,
      mr,
      bytes,
      ::cuda::no_init,
      ::cuda::std::execution::prop{::cuda::allocation_alignment, rmm::CUDA_ALLOCATION_ALIGNMENT});
  }
}

/// Preserve RMM's 256-byte alignment without rounding CUDA allocations up to 256 bytes.
template <typename Storage>
[[nodiscard]] column_data_buffer make_fixed_width_column_buffer(std::size_t count,
                                                                ::cuda::stream_ref stream,
                                                                rmm::device_async_resource_ref mr)
{
  if constexpr (std::is_same_v<column_data_buffer, rmm::device_buffer>) {
    return make_column_data_buffer(count * sizeof(Storage), stream, mr);
  } else {
    return make_typed_column_buffer<Storage>(count, stream, mr).template as_bytes<std::byte>();
  }
}

/// Copy bytes into the buffer type owned by cuDF columns.
[[nodiscard]] inline column_data_buffer copy_column_data_buffer(void const* source,
                                                                std::size_t bytes,
                                                                ::cuda::stream_ref stream,
                                                                rmm::device_async_resource_ref mr)
{
  auto buffer = make_column_data_buffer(bytes, stream, mr);
  if (bytes) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(buffer.data(), source, bytes, cudaMemcpyDefault, stream.get()));
  }
  return buffer;
}

/// Transfer string character storage without copying its allocation.
template <typename Buffer>
[[nodiscard]] auto strings_data_buffer(Buffer buffer)
{
  if constexpr (std::is_same_v<Buffer, rmm::device_uvector<char>>) {
    return buffer.release();
  } else if constexpr (std::is_same_v<Buffer, rmm::device_buffer> ||
                       std::is_same_v<Buffer, ::cuda::device_buffer<char>>) {
    return buffer;
  } else {
    return std::move(buffer).template as_bytes<char>();
  }
}

}  // namespace sirius
