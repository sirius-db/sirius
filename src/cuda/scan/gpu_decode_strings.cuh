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

// String-codec decode entry for the GPU-native scan path. Sibling to
// `gpu_decode_table` for fixed-width columns. Codecs: DICTIONARY, FSST,
// DICT_FSST. Headers parse on device; FSST symbol tables go through the
// opaque `duckdb_fsst_import` on host before upload.

#include "cuda/scan/gpu_native_decode.cuh"

#include <cudf/column/column.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <duckdb/common/enums/compression_type.hpp>

#include <cstdint>
#include <memory>
#include <vector>

namespace sirius::cuda::scan {

/// Per-segment descriptor. Mirrors `gpu_segment_desc` plus `seg_row_start`
/// for the chunking path. Codec-specific metadata is parsed on device.
struct gpu_string_segment_desc {
  uint8_t const* d_bytes;      ///< device pointer to the segment's first byte
  uint32_t bytes_size;         ///< size of the buffer behind d_bytes
  uint32_t row_offset;         ///< column-relative starting row index
  uint32_t row_count;          ///< rows produced by this segment (or chunk slice)
  uint32_t seg_row_start;      ///< rows skipped at the segment head when chunked
  uint32_t max_string_length;  ///< DuckDB segment-stat upper bound on decoded
                               ///  chars per row; 0 = unknown (forces a sync)
};

/// A run of segments sharing one codec.
struct gpu_string_codec_run {
  duckdb::CompressionType codec;
  std::vector<gpu_string_segment_desc> segments;
};

/// Inputs for one varchar column. Mixed-codec columns share one prefix sum
/// across all runs. `validity` is UNCOMPRESSED-only, matching the fixed-
/// width dispatcher's contract.
struct gpu_string_column_decode_input {
  std::vector<gpu_string_codec_run> data;
  std::vector<gpu_codec_run> validity;
  uint32_t total_rows;
  bool has_nulls;
};

/// Decode a varchar column; throws on invalid segment metadata or unsupported codecs.
/// Host syncs: headers per non-empty DICTIONARY/FSST/DICT_FSST run; prepared data per
/// DICT_FSST run with rows; descriptor uploads; optional chars sizing when the length
/// bound is unknown or pathological; null-count read-back when a mask is present.
std::unique_ptr<cudf::column> gpu_decode_strings_column(gpu_string_column_decode_input const& col,
                                                        ::cuda::stream_ref stream,
                                                        ::cuda::mr::device_resource_ref mr);

/// Decode a varchar column to a DICTIONARY32 column (INT32 codes over distinct, sorted keys)
/// without gathering strings: every segment's dictionary entries are stacked and deduplicated once,
/// then each row's code is remapped onto the merged keys. Null when a run is not DICT_FSST, so the
/// caller decodes strings instead. A STRING column when a segment stores no dictionary (FSST_ONLY):
/// it is decoded from the state already prepared rather than leaving the caller to prepare again.
/// Also a STRING column when the merged keys take more than @p max_keys_bytes.
std::unique_ptr<cudf::column> gpu_decode_strings_dictionary_column(
  gpu_string_column_decode_input const& col,
  std::size_t max_keys_bytes,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr);

}  // namespace sirius::cuda::scan
