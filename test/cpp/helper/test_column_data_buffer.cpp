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

#include "catch.hpp"
#include "cudf/column_data_buffer.hpp"

#include <cudf/column/column.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>

#include <rmm/aligned.hpp>

#include <cuda/memory_resource>

#include <array>
#include <cstddef>
#include <type_traits>
#include <utility>

namespace {

struct resource_state {
  alignas(rmm::CUDA_ALLOCATION_ALIGNMENT) std::array<std::byte, 512> storage{};
  int allocations                  = 0;
  int deallocations                = 0;
  std::size_t allocated_bytes      = 0;
  std::size_t allocated_alignment  = 0;
  bool matching_free               = false;
  cudaStream_t allocation_stream   = nullptr;
  cudaStream_t deallocation_stream = nullptr;
};

struct counting_resource {
  resource_state* state;

  void* allocate_sync(std::size_t bytes, std::size_t alignment)
  {
    REQUIRE(bytes <= state->storage.size());
    REQUIRE(alignment <= rmm::CUDA_ALLOCATION_ALIGNMENT);
    ++state->allocations;
    state->allocated_bytes     = bytes;
    state->allocated_alignment = alignment;
    return state->storage.data();
  }
  void deallocate_sync(void* ptr, std::size_t bytes, std::size_t alignment) noexcept
  {
    ++state->deallocations;
    state->matching_free = ptr == state->storage.data() && bytes == state->allocated_bytes &&
                           alignment == state->allocated_alignment;
  }
  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment)
  {
    state->allocation_stream = stream.get();
    return allocate_sync(bytes, alignment);
  }
  void deallocate(::cuda::stream_ref stream,
                  void* ptr,
                  std::size_t bytes,
                  std::size_t alignment) noexcept
  {
    state->deallocation_stream = stream.get();
    deallocate_sync(ptr, bytes, alignment);
  }
  friend void get_property(counting_resource const&, ::cuda::mr::device_accessible) noexcept {}
  friend bool operator==(counting_resource const& a, counting_resource const& b) noexcept
  {
    return a.state == b.state;
  }
};

}  // namespace

TEST_CASE("Column character buffers retain byte ownership and allocator alignment",
          "[column_data_buffer]")
{
  resource_state resource;
  counting_resource allocator{&resource};
  auto const stream = ::cuda::stream_ref{cudaStreamPerThread};
  auto const mr     = ::cuda::mr::device_resource_ref{allocator};
  {
    auto data = sirius::make_column_data_buffer(17, stream, mr);
    REQUIRE(data.size() == 17);
    REQUIRE(static_cast<void*>(data.data()) == resource.storage.data());
    REQUIRE(resource.allocations == 1);
    REQUIRE(resource.allocation_stream == stream.get());
    REQUIRE(resource.allocated_alignment == rmm::CUDA_ALLOCATION_ALIGNMENT);
    auto chars = sirius::strings_data_buffer(std::move(data));
    REQUIRE(chars.size() == 17);
    REQUIRE(static_cast<void*>(chars.data()) == resource.storage.data());
    REQUIRE(chars.stream() == stream);
    REQUIRE(resource.allocations == 1);
    REQUIRE(resource.deallocations == 0);
  }
  REQUIRE(resource.deallocations == 1);
  REQUIRE(resource.deallocation_stream == stream.get());
  REQUIRE(resource.matching_free);
}

TEST_CASE("Empty column character buffers need neither allocation nor copy", "[column_data_buffer]")
{
  resource_state resource;
  counting_resource allocator{&resource};
  auto const stream = ::cuda::stream_ref{cudaStreamPerThread};
  {
    auto data = sirius::copy_column_data_buffer(
      nullptr, 0, stream, ::cuda::mr::device_resource_ref{allocator});
    auto chars = sirius::strings_data_buffer(std::move(data));
    REQUIRE(chars.size() == 0);
    REQUIRE(chars.data() == nullptr);
    REQUIRE(chars.stream() == stream);
  }
  REQUIRE(resource.allocations == 0);
  REQUIRE(resource.deallocations == 0);
}

TEST_CASE("Columns adopt and release character storage without reallocating",
          "[column_data_buffer]")
{
  resource_state resource;
  counting_resource allocator{&resource};
  auto const stream = ::cuda::stream_ref{cudaStreamPerThread};
  auto const mr     = ::cuda::mr::device_resource_ref{allocator};
  {
    auto data = sirius::make_column_data_buffer(17, stream, mr);
    cudf::column column{cudf::data_type{cudf::type_id::UINT8},
                        17,
                        sirius::strings_data_buffer(std::move(data)),
                        cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr),
                        0};
    REQUIRE(column.view().head<void>() == resource.storage.data());
    auto contents = column.release();
    REQUIRE(contents.data->size() == 17);
    REQUIRE(static_cast<void*>(contents.data->data()) == resource.storage.data());
    REQUIRE(contents.data->stream() == stream);
    REQUIRE(resource.allocations == 1);
    REQUIRE(resource.deallocations == 0);
  }
  REQUIRE(resource.deallocations == 1);
  REQUIRE(resource.matching_free);
  REQUIRE(resource.deallocation_stream == stream.get());
}

TEST_CASE("Typed string buffers transfer their allocation to column storage",
          "[column_data_buffer]")
{
  resource_state resource;
  counting_resource allocator{&resource};
  auto const stream = ::cuda::stream_ref{cudaStreamPerThread};
  auto const mr     = ::cuda::mr::device_resource_ref{allocator};
  {
    auto input = sirius::make_typed_column_buffer<char>(17, stream, mr);
    REQUIRE(resource.allocated_alignment == alignof(char));
    auto chars = sirius::strings_data_buffer(std::move(input));
    using expected_buffer =
      decltype(sirius::strings_data_buffer(std::declval<sirius::column_data_buffer>()));
    static_assert(std::is_same_v<decltype(chars), expected_buffer>);
    REQUIRE(chars.size() == 17);
    REQUIRE(static_cast<void*>(chars.data()) == resource.storage.data());
    REQUIRE(chars.stream() == stream);
    REQUIRE(resource.allocations == 1);
    REQUIRE(resource.deallocations == 0);
  }
  REQUIRE(resource.deallocations == 1);
  REQUIRE(resource.matching_free);
  REQUIRE(resource.deallocation_stream == stream.get());
}
