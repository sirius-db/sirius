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

#include <cudf/types.hpp>

#include <cuda/stream>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace sirius::cuda {

// Append offsets from a zero-based string column, shifted by its output character position.
// Input and output each use INT32 or INT64 with matching device buffers. Only the last segment
// includes the trailing offset. The return value is the launch status. Keep both buffers valid
// until the queued offset writes finish on stream.
cudaError_t append_string_offsets(void* output,
                                  cudf::type_id output_type,
                                  void const* input,
                                  cudf::type_id input_type,
                                  cudf::size_type num_offsets,
                                  std::int64_t character_offset,
                                  ::cuda::stream_ref stream);

// Add a segment to a zero-initialized destination mask. A null input represents all valid rows.
// Calls for adjacent segments must be ordered on the same stream.
cudaError_t append_concat_validity(cudf::bitmask_type* output,
                                   cudf::bitmask_type const* input,
                                   cudf::size_type output_row,
                                   cudf::size_type rows,
                                   ::cuda::stream_ref stream);

struct concat_segment {
  char const* data;
  void const* offsets;
  cudf::bitmask_type const* validity;
  std::size_t data_bytes;
  std::size_t output_byte;
  unsigned output_row;
  unsigned rows;
  bool wide_offsets;
  bool includes_trailing_offset;
};

// Pass small groups by value so concatenation needs no additional device allocation.
struct concat_segment_group {
  static constexpr unsigned capacity = 16;
  concat_segment segments[capacity]{};
  unsigned count = 0;
};

cudaError_t copy_concat_segments(char* data,
                                 void* offsets,
                                 bool wide_offsets,
                                 cudf::bitmask_type* validity,
                                 concat_segment_group const& group,
                                 ::cuda::stream_ref stream);

}  // namespace sirius::cuda
