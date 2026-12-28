// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/aligned.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/std/execution>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <type_traits>
#include <utility>

namespace simpatico {

using column_data_buffer = typename decltype(cudf::column::contents::data)::element_type;

// Keep the alignment required by vector loads and nvCOMP frame payloads.
template <typename Buffer = column_data_buffer>
[[nodiscard]] Buffer make_column_data_buffer(std::size_t bytes,
                                             ::cuda::stream_ref stream,
                                             ::cuda::mr::device_resource_ref mr)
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

// Over a copy of @p resource, so the buffer may outlive the caller's.
template <typename Buffer = column_data_buffer, typename Resource>
[[nodiscard]] Buffer make_column_data_buffer_from(std::size_t bytes,
                                                  ::cuda::stream_ref stream,
                                                  Resource resource)
{
  if constexpr (std::is_same_v<Buffer, rmm::device_buffer>) {
    return Buffer(bytes, stream, std::move(resource));
  } else {
    return Buffer(
      stream,
      std::move(resource),
      bytes,
      ::cuda::no_init,
      ::cuda::std::execution::prop{::cuda::allocation_alignment, rmm::CUDA_ALLOCATION_ALIGNMENT});
  }
}

[[nodiscard]] inline column_data_buffer copy_column_data_buffer(void const* source,
                                                                std::size_t bytes,
                                                                ::cuda::stream_ref stream,
                                                                ::cuda::mr::device_resource_ref mr)
{
  auto buffer = make_column_data_buffer(bytes, stream, mr);
  if (bytes != 0) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(buffer.data(), source, bytes, cudaMemcpyDefault, stream.get()));
  }
  return buffer;
}

// @p buffer as an rmm::device_buffer: itself when it is one, else copied from it on @p stream into
// @p mr.
template <typename Buffer = column_data_buffer>
[[nodiscard]] rmm::device_buffer to_rmm_device_buffer(Buffer&& buffer,
                                                      ::cuda::stream_ref stream,
                                                      ::cuda::mr::device_resource_ref mr)
{
  static_assert(!std::is_lvalue_reference_v<Buffer>, "takes the buffer");
  if constexpr (std::is_same_v<Buffer, rmm::device_buffer>) {
    return std::move(buffer);
  } else {
    rmm::device_buffer out(buffer.size(), stream, mr);
    if (buffer.size() != 0) {
      CUDF_CUDA_TRY(
        cudaMemcpyAsync(out.data(), buffer.data(), buffer.size(), cudaMemcpyDefault, stream.get()));
    }
    // Freed on the copy's stream, after it has read the source.
    buffer.destroy(stream);
    return out;
  }
}

template <typename Buffer>
[[nodiscard]] auto strings_data_buffer(Buffer buffer)
{
  if constexpr (std::is_same_v<Buffer, rmm::device_buffer>) {
    return buffer;
  } else {
    return std::move(buffer).template as_bytes<char>();
  }
}

}  // namespace simpatico
