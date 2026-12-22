// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda/stream_ref>

#include <sirius-c/arrow.h>

#include <cstddef>
#include <functional>
#include <memory>

namespace cudf {
class table_view;
}

namespace sirius::output {

struct release_arrow_array {
  void operator()(ArrowArray* array) const noexcept
  {
    if (array->release) array->release(array);
    delete array;
  }
};
using owned_arrow_array = std::unique_ptr<ArrowArray, release_arrow_array>;

// An optional allocator for tests. Successful allocations must be compatible with std::free.
using host_buffer_allocator = std::function<void*(std::size_t)>;

// Export supported numeric, Boolean, String and Date32 columns to independently owned host buffers.
// String offsets are rebased for slices; UTF-8 batches must fit signed 32-bit offsets.
owned_arrow_array export_host_arrow(const cudf::table_view& table,
                                    ::cuda::stream_ref stream,
                                    const host_buffer_allocator& allocate);

}  // namespace sirius::output
