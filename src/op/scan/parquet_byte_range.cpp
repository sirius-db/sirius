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

#include "op/scan/parquet_byte_range.hpp"

#include "sirius/exception.hpp"

#include <algorithm>
#include <iterator>
#include <limits>
#include <optional>

namespace sirius::op::scan::detail {

namespace {

std::optional<std::int64_t> recorded_start_offset(cudf::io::parquet::FileMetaData const& metadata,
                                                  std::size_t index)
{
  auto const& row_group = metadata.row_groups.at(index);
  auto start            = std::numeric_limits<std::int64_t>::max();
  if (row_group.file_offset.has_value() && *row_group.file_offset > 0) {
    start = std::min(start, *row_group.file_offset);
  }
  if (!row_group.columns.empty()) {
    auto const& first_column = row_group.columns.front().meta_data;
    for (auto const offset : {first_column.data_page_offset,
                              first_column.index_page_offset,
                              first_column.dictionary_page_offset}) {
      if (offset > 0) { start = std::min(start, offset); }
    }
  }
  if (start == std::numeric_limits<std::int64_t>::max()) return std::nullopt;
  return start;
}

}  // namespace

std::int64_t row_group_start_offset(cudf::io::parquet::FileMetaData const& metadata,
                                    std::size_t index)
{
  auto const start = recorded_start_offset(metadata, index);
  if (!start) {
    throw sirius::invalid_input_exception(
      "parquet row group {} has no page or file offset; byte-range ownership would be "
      "undefined",
      index);
  }
  return *start;
}

std::vector<cudf::size_type> row_groups_in_byte_range(
  cudf::io::parquet::FileMetaData const& metadata, std::uint64_t start, std::uint64_t length)
{
  std::vector<cudf::size_type> owned;
  if (length == 0) { return owned; }
  if (length > std::numeric_limits<std::uint64_t>::max() - start) {
    throw sirius::invalid_input_exception(
      "byte range ({}, {}) overflows a 64-bit offset", start, length);
  }
  auto const end = start + length;
  for (std::size_t i = 0; i < metadata.row_groups.size(); ++i) {
    auto const rg_start = static_cast<std::uint64_t>(row_group_start_offset(metadata, i));
    if (start <= rg_start && rg_start < end) { owned.push_back(static_cast<cudf::size_type>(i)); }
  }
  return owned;
}

std::optional<std::vector<cudf::size_type>> row_groups_in_sorted_ranges(
  cudf::io::parquet::FileMetaData const& metadata,
  std::span<std::pair<std::uint64_t, std::uint64_t> const> ranges,
  std::uint64_t file_bytes,
  std::uint64_t& comparisons)
{
  std::vector<cudf::size_type> owned;
  for (std::size_t i = 0; i < metadata.row_groups.size(); ++i) {
    auto const recorded = recorded_start_offset(metadata, i);
    if (!recorded || static_cast<std::uint64_t>(*recorded) >= file_bytes) return std::nullopt;
    auto const start = static_cast<std::uint64_t>(*recorded);
    auto const next  = std::upper_bound(
      ranges.begin(), ranges.end(), start, [&](std::uint64_t offset, auto const& range) {
        ++comparisons;
        return offset < range.first;
      });
    if (next == ranges.begin()) continue;
    auto const& [begin, length] = *std::prev(next);
    ++comparisons;
    if (start - begin < length) owned.push_back(static_cast<cudf::size_type>(i));
  }
  return owned;
}

void require_row_groups_in_file(cudf::io::parquet::FileMetaData const& metadata,
                                std::uint64_t file_bytes)
{
  for (std::size_t i = 0; i < metadata.row_groups.size(); ++i) {
    auto const rg_start = static_cast<std::uint64_t>(row_group_start_offset(metadata, i));
    if (rg_start >= file_bytes) {
      throw sirius::invalid_input_exception(
        "parquet row group {} starts at byte {}, at or past the end of its file of {} bytes; no "
        "byte range would own it",
        i,
        rg_start,
        file_bytes);
    }
  }
}

}  // namespace sirius::op::scan::detail
