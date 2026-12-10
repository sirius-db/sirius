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

//! @file
//! Overlay of UNCOMPRESSED DuckDB validity segments onto a cuDF null mask, shared by
//! the fixed-width (`gpu_decode_table`) and varchar (`gpu_decode_strings_column`)
//! decoders.

#include "cuda/scan/gpu_native_decode.cuh"

#include <cudf/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream>

namespace sirius::cuda::scan {

/// Writes every segment of the UNCOMPRESSED validity @p run into @p d_mask, a cuDF
/// null mask covering the column's @p total_rows rows. A segment sets exactly the mask bits
/// `[row_offset, row_offset + row_count)`, from bit 0 onward of its bytes in DuckDB's
/// little-endian bit order (the same as cuDF's), and leaves every other bit as it was.
///
/// `row_offset` need not be a multiple of 8: a decode batch stacks row groups whose
/// row counts are arbitrary, so segments of a column can share a byte or a mask word.
/// The segments must be disjoint.
///
/// Throws `std::runtime_error`, prefixed with @p caller, on a non-UNCOMPRESSED codec, a
/// segment whose bytes cannot hold `row_count` bits, or a segment that extends past
/// @p total_rows.
void overlay_validity_run(gpu_codec_run const& run,
                          cudf::bitmask_type* d_mask,
                          uint32_t total_rows,
                          char const* caller,
                          ::cuda::stream_ref stream,
                          rmm::device_async_resource_ref mr);

}  // namespace sirius::cuda::scan
