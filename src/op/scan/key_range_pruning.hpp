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

// Skipping Parquet row groups with the key range of a join's dynamic filter.
//
// A membership filter built from a whole build side carries the smallest and largest key
// (`dynamic_filter_key_range`). A row group whose footer statistics put every value of the probe
// column outside that range holds no row the filter keeps, so a read leaves it out: that read
// neither fetches nor decodes it. Host-only; nothing here touches the GPU.

#include "helper/logical_type.hpp"
#include "op/dynamic_filter/sirius_dynamic_filter.hpp"
#include "op/scan/scan_plan.hpp"

#include <cudf/io/parquet_schema.hpp>
#include <cudf/types.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace sirius::op::scan {

/// One column of a scan that a published key range restricts.
struct key_range_column {
  /// Where the column is among those the reader produces (`scan_plan::data_columns`). The scan's
  /// name for it is left out on purpose: a read binds its columns to the file's in its own way
  /// (see `row_groups_within_key_ranges`), and only that binding says whose statistics apply.
  std::size_t batch_index;
  cudf::type_id type;  ///< cuDF type the scan decodes the column to
  sirius::op::dynamic_filter_key_range range;

  [[nodiscard]] bool operator==(key_range_column const&) const = default;
};

/**
 * @brief The key ranges of @p filters that restrict a data column of @p plan
 *
 * One entry per filter that carries a range, does not keep NULL probe rows, and targets a column
 * the reader produces (hive partitions and virtual columns have no footer statistics) that the
 * scan reads as a type of the range's family. Two filters on one column give two entries; a row
 * group must pass both.
 *
 * @param returned_types The scan's DuckDB schema, indexed by `scan_plan::data_column::primary_idx`
 */
[[nodiscard]] std::vector<key_range_column> key_range_columns(
  sirius::op::dynamic_filter_snapshot const& filters,
  scan_plan const& plan,
  std::span<sirius::logical_type const> returned_types);

/// What a footer's statistics say about a selection of row groups.
struct key_range_selection {
  /// The row groups that may hold a key, in the order given.
  std::vector<cudf::size_type> row_groups;
  /// How many of the given row groups had bounds to compare with a range. The others were kept
  /// without a test: the footer has no usable statistic for them.
  std::size_t compared = 0;
};

/// The smallest and largest value a footer records for a chunk.
struct footer_bounds {
  std::int64_t low  = 0;
  std::int64_t high = 0;
};

/**
 * @brief The bounds the footer gives chunk @p chunk of @p row_group, an INT32 or INT64 chunk
 *
 * `min_value`/`max_value` count only when the footer's `column_orders` gives the leaf TYPE_ORDER:
 * the format leaves them undefined otherwise. The deprecated `min`/`max`, which writers compared
 * as signed values, serve then. nullopt when neither pair is usable. The bounds are those of a
 * signed column: take @p chunk from @ref key_column_chunk.
 */
[[nodiscard]] std::optional<footer_bounds> chunk_bounds(
  cudf::io::parquet::FileMetaData const& metadata,
  cudf::io::parquet::RowGroup const& row_group,
  std::size_t chunk);

/**
 * @brief The chunk of the column a scan reads as its column @p position, named @p name, when that
 * is one signed INT32 or INT64 leaf of cuDF type @p type whichever way a read binds it
 *
 * A read takes a scan's columns by name or, without names, by position in file order (see
 * `row_groups_within_key_ranges`). The two can bind different fields of a file, as when DuckDB's
 * `schema` option renames its columns by field id, and the statistics of one say nothing about the
 * rows of the other. nullopt unless both bind the same top-level field, a signed INT32 or INT64
 * leaf that decodes to @p type: a bound of another width (an INT64 column the scan reads as
 * INTEGER) does not describe the values the scan produces.
 *
 * @param column_count How many columns the scan has
 * @param type The cuDF type the scan reads the column as
 */
[[nodiscard]] std::optional<std::size_t> key_column_chunk(
  cudf::io::parquet::FileMetaData const& metadata,
  std::string const& name,
  std::size_t position,
  std::size_t column_count,
  cudf::type_id type);

/**
 * @brief The row groups of @p row_groups that may hold a value inside every range of @p columns
 *
 * A range applies to the file column the read takes its column from, which @p read_names decides:
 *
 * - With names (the reader was told which columns to read), column `d` of the read is the file's
 *   top-level column named `read_names[d]`.
 * - Without (the reader takes every column in file order), column `d` is the file's `d`-th
 *   top-level column, whatever the scan calls it. A scan may know a column by another name than
 *   the file does, and the file may hold a different column under the scan's name.
 *
 * Either way the read has to give the scan its columns one for one: as many names as
 * @p column_count, or a file with as many top-level columns. A read of another width is not the
 * one the scan planned, a place in it says nothing about a column of the scan, and every row
 * group is kept.
 *
 * A row group is dropped only when its footer proves it: that column is a top-level signed INT32
 * or INT64 leaf (plain integers or DATE) that decodes to the type the scan reads it as, it has a
 * pair of bounds in an order the footer defines, and they lie wholly below or above the range.
 * Anything else keeps the row group: a missing or malformed statistic, another physical or logical
 * type, a nested or repeated column, a file whose column type differs from the scan's.
 *
 * @param read_names The reader's column names, as `parquet_reader_options::get_column_names` gives
 * them for the read of this file
 * @param column_count How many columns the scan takes from the reader
 * (`scan_plan::data_columns`), which `key_range_column::batch_index` counts in
 */
[[nodiscard]] key_range_selection row_groups_within_key_ranges(
  cudf::io::parquet::FileMetaData const& metadata,
  std::span<cudf::size_type const> row_groups,
  std::span<key_range_column const> columns,
  std::optional<std::vector<std::string>> const& read_names,
  std::size_t column_count);

}  // namespace sirius::op::scan
