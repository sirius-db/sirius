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

// cudf
#include <cudf/io/parquet_schema.hpp>
#include <cudf/types.hpp>

// standard library
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace sirius::op::scan::detail {

/**
 * @brief Byte offset where row group @p index starts, per the StarRocks reader convention.
 *
 * A distributed byte-range scan is correct only if every reader of the same file derives the
 * same start offset per row group — the FE load-balances splits assuming its readers follow
 * the StarRocks BE rule (be/src/formats/parquet/utils.cpp): the minimum of the first column
 * chunk's data/index/dictionary page offsets and the row group's own file_offset, where each
 * candidate counts only when present. cudf's thrift structs carry no __isset, so an offset
 * of 0 is treated as absent (real offsets start after the 4-byte magic).
 *
 * That differs from the BE in one case: a writer that sets `file_offset = 0` makes the BE start
 * the row group at byte 0, while this rule falls back to the page offsets. Exactly-once reads
 * only need every reader of a file to apply the same rule, so splits read by Sirius CNs alone
 * stay correct; only a file split between BEs and Sirius CNs could disagree.
 *
 * @throws sirius::invalid_input_exception if no candidate offset is present — ownership
 *         would be undefined, and guessing risks reading rows twice or not at all.
 */
[[nodiscard]] std::int64_t row_group_start_offset(cudf::io::parquet::FileMetaData const& metadata,
                                                  std::size_t index);

/**
 * @brief Row groups owned by the byte range [start, start+length).
 *
 * Ownership is start-offset containment: row group i belongs to the range iff
 * `start <= row_group_start_offset(i) < start + length`. A row group straddling the range end
 * is still owned in full by this range (the byte range bounds ownership, not I/O), and a range
 * that contains no start offset owns nothing — the caller must treat that as a valid empty
 * scan. Together these make any exact tiling of the file read every row group exactly once.
 *
 * @return Indices into @p metadata.row_groups, ascending.
 * @throws sirius::invalid_input_exception if `start + length` overflows.
 */
[[nodiscard]] std::vector<cudf::size_type> row_groups_in_byte_range(
  cudf::io::parquet::FileMetaData const& metadata, std::uint64_t start, std::uint64_t length);

/// For sorted, disjoint (start, length) ranges, look up each group in O(log(ranges + 1)).
/// An empty result owns no groups. A missing start or one outside the opened file invalidates
/// the assignment, even in a gap; return nullopt so the caller can report it without a message.
[[nodiscard]] std::optional<std::vector<cudf::size_type>> row_groups_in_sorted_ranges(
  cudf::io::parquet::FileMetaData const& metadata,
  std::span<std::pair<std::uint64_t, std::uint64_t> const> ranges,
  std::uint64_t file_bytes,
  std::uint64_t& comparisons);

/**
 * @brief Refuses a footer with a row group that starts at or past the end of its file.
 *
 * The ranges of a split tile the file's bytes, so no range holds such an offset: no reader
 * would own the row group, and its rows would be lost with no error.
 *
 * @param file_bytes The size of the file @p metadata was read from.
 * @throws sirius::invalid_input_exception naming the first such row group.
 */
void require_row_groups_in_file(cudf::io::parquet::FileMetaData const& metadata,
                                std::uint64_t file_bytes);

}  // namespace sirius::op::scan::detail
