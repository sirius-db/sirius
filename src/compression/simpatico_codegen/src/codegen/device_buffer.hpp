// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cudf/column/column.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/version_config.hpp>

#include <rmm/aligned.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/resource_ref.hpp>

#if CUDF_VERSION_MAJOR > 26 || (CUDF_VERSION_MAJOR == 26 && CUDF_VERSION_MINOR >= 12)
#include <cuda/buffer>
#include <cuda/memory_resource>
#include <cuda/std/execution>
#endif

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
                                             rmm::device_async_resource_ref mr)
{
  if constexpr (std::is_same_v<Buffer, rmm::device_buffer>) {
    return Buffer(bytes, stream, mr);
  }
#if CUDF_VERSION_MAJOR > 26 || (CUDF_VERSION_MAJOR == 26 && CUDF_VERSION_MINOR >= 12)
  else {
    return Buffer(
      stream,
      mr,
      bytes,
      ::cuda::no_init,
      ::cuda::std::execution::prop{::cuda::allocation_alignment, rmm::CUDA_ALLOCATION_ALIGNMENT});
  }
#endif
}

[[nodiscard]] inline column_data_buffer copy_column_data_buffer(void const* source,
                                                                std::size_t bytes,
                                                                ::cuda::stream_ref stream,
                                                                rmm::device_async_resource_ref mr)
{
  auto buffer = make_column_data_buffer(bytes, stream, mr);
  if (bytes != 0) {
    CUDF_CUDA_TRY(cudaMemcpyAsync(buffer.data(), source, bytes, cudaMemcpyDefault, stream.get()));
  }
  return buffer;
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
