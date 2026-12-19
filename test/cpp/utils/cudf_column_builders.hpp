/*
 * Copyright 2025, Sirius Contributors.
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

/**
 * @file cudf_column_builders.hpp
 * @brief Builders that turn host vectors into cuDF columns for tests.
 *
 * An empty `valids` vector builds a column without a null mask; otherwise `valids[i]` says whether
 * row `i` is valid. A NULL row of a fixed-width column keeps the payload its `vals` entry gives it;
 * a NULL row of a strings column is empty.
 */

#include "cudf/column_data_buffer.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/device_buffer.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <catch.hpp>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace sirius::test {

// Wait for the copy before the caller can release its host storage.
inline void upload_column_buffer(void* device,
                                 void const* host,
                                 std::size_t bytes,
                                 ::cuda::stream_ref stream)
{
  if (bytes == 0) { return; }
  REQUIRE(cudaMemcpyAsync(device, host, bytes, cudaMemcpyHostToDevice, stream.get()) ==
          cudaSuccess);
  REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
}

// Build the column buffers on the host and copy each buffer to the device once.
inline auto make_mask_from_valids(std::vector<bool> const& valids,
                                  cudf::size_type& null_count,
                                  ::cuda::stream_ref stream,
                                  ::cuda::mr::device_resource_ref mr)
{
  auto const n = static_cast<cudf::size_type>(valids.size());
  // cuDF reads masks in 64-byte padded units, so the buffer must have the padded allocation size.
  std::vector<cudf::bitmask_type> host(
    cudf::bitmask_allocation_size_bytes(n) / sizeof(cudf::bitmask_type), 0u);
  null_count = 0;
  for (cudf::size_type i = 0; i < n; ++i) {
    if (valids[i]) {
      host[i / 32] |= (1u << (i % 32));
    } else {
      ++null_count;
    }
  }
  auto mask = cudf::create_null_mask(n, cudf::mask_state::UNINITIALIZED, stream, mr);
  upload_column_buffer(mask.data(), host.data(), host.size() * sizeof(cudf::bitmask_type), stream);
  return mask;
}

template <typename T>
std::unique_ptr<cudf::column> make_bulk_column(cudf::data_type type,
                                               std::vector<T> const& vals,
                                               std::vector<bool> const& valids,
                                               ::cuda::stream_ref stream,
                                               ::cuda::mr::device_resource_ref mr)
{
  auto const n               = static_cast<cudf::size_type>(vals.size());
  cudf::size_type null_count = 0;
  auto mask = valids.empty() ? cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr)
                             : make_mask_from_valids(valids, null_count, stream, mr);
  std::unique_ptr<cudf::column> col;
  if (cudf::is_timestamp(type)) {
    col = cudf::make_timestamp_column(type, n, std::move(mask), null_count, stream, mr);
  } else if (cudf::is_fixed_point(type)) {
    col = cudf::make_fixed_point_column(type, n, std::move(mask), null_count, stream, mr);
  } else {
    col = cudf::make_numeric_column(type, n, std::move(mask), null_count, stream, mr);
  }
  // `std::vector<bool>` has no contiguous storage.
  if constexpr (std::is_same_v<T, bool>) {
    std::vector<std::uint8_t> const bytes(vals.begin(), vals.end());
    upload_column_buffer(
      col->mutable_view().head<std::uint8_t>(), bytes.data(), bytes.size(), stream);
  } else {
    upload_column_buffer(
      col->mutable_view().head<T>(), vals.data(), vals.size() * sizeof(T), stream);
  }
  return col;
}

inline std::unique_ptr<cudf::column> make_bulk_strings(std::vector<std::string> const& strs,
                                                       std::vector<bool> const& valids,
                                                       ::cuda::stream_ref stream,
                                                       ::cuda::mr::device_resource_ref mr)
{
  auto const n = static_cast<cudf::size_type>(strs.size());
  std::vector<std::int32_t> offsets(static_cast<std::size_t>(n) + 1, 0);
  std::string chars;
  for (cudf::size_type i = 0; i < n; ++i) {
    offsets[i] = static_cast<std::int32_t>(chars.size());
    if (valids.empty() || valids[i]) { chars += strs[i]; }
  }
  offsets[n] = static_cast<std::int32_t>(chars.size());
  auto offsets_col =
    make_bulk_column<std::int32_t>(cudf::data_type{cudf::type_id::INT32}, offsets, {}, stream, mr);
  auto chars_buf = sirius::make_column_data_buffer(chars.size(), stream, mr);
  upload_column_buffer(chars_buf.data(), chars.data(), chars.size(), stream);
  cudf::size_type null_count = 0;
  auto mask = valids.empty() ? cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr)
                             : make_mask_from_valids(valids, null_count, stream, mr);
  return cudf::make_strings_column(n,
                                   std::move(offsets_col),
                                   sirius::strings_data_buffer(std::move(chars_buf)),
                                   null_count,
                                   std::move(mask));
}

}  // namespace sirius::test
