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

#include "data/batch_properties.hpp"

#include <cudf/io/parquet_schema.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace sirius::op {
class sirius_physical_operator;
class sirius_physical_table_scan;
}  // namespace sirius::op

namespace sirius::scan_manager {
class sirius_scan_manager;
}

namespace sirius::planner {

/// A row group's statistics on a key column.
struct key_row_group {
  std::int64_t min          = 0;
  std::int64_t max          = 0;
  std::int64_t rows         = 0;
  bool may_have_nulls       = true;
  std::int64_t start_offset = 0;
};

/**
 * @brief @p column's statistics in each row group of @p metadata, in file order.
 *
 * @return nullopt when the column is not a top-level INT32 or INT64 column, or a row group has no
 *         exact min and max for it.
 */
[[nodiscard]] std::optional<std::vector<key_row_group>> key_row_groups(
  cudf::io::parquet::FileMetaData const& metadata, std::string const& column);

/// Whether each row group starts at or after the key where the one before it ends.
[[nodiscard]] bool ascending_row_groups(std::span<key_row_group const> row_groups);

/// @p row_groups by their first key: a table's row groups in key order, whatever its file order.
[[nodiscard]] std::vector<key_row_group> by_min_key(std::vector<key_row_group> row_groups);

/// Where the planners get a scan's files and a file's footer.
struct scan_sources {
  /// A scan's files in the order its lowering lists them; empty for a scan the planners skip.
  std::function<std::vector<std::string>(op::sirius_physical_table_scan&)> files;
  std::function<std::shared_ptr<cudf::io::parquet::FileMetaData const>(std::string const&)> footer;
  /// Whether a pinned table serves these files; its scan's batches carry the pin's ordering. Null
  /// when nothing is pinned.
  std::function<bool(std::span<std::string const>)> pinned;
};

/// The local files of a `read_parquet` or `parquet_scan`, and their footers from @p scan_manager.
[[nodiscard]] scan_sources parquet_scan_sources(scan_manager::sirius_scan_manager& scan_manager);

/// A scan's output column.
struct scan_column {
  op::sirius_physical_table_scan* scan = nullptr;
  std::size_t column                   = 0;
  bool operator<(scan_column const& o) const
  {
    return std::tie(scan, column) < std::tie(o.scan, o.column);
  }
};

/// Scan columns joined or grouped on, as classes of columns equated by join conditions.
struct key_classes {
  std::vector<scan_column> columns;  ///< In the order first seen, so every worker numbers alike.
  std::vector<std::size_t> parent;

  /// The index of @p c, added as a class of its own when new.
  std::size_t add(scan_column c);
  /// The index of the first column of column @p i's class.
  std::size_t find(std::size_t i);
  /// Merges the classes of columns @p a and @p b.
  void join(std::size_t a, std::size_t b);
};

/**
 * @brief The key columns of @p root: the scan columns a hash join's equality condition, a dense
 * count join or a grouping uses, traced through filters, projections, joins, groupings and CTE
 * scans. Columns a join condition equates are one class.
 */
[[nodiscard]] key_classes scan_keys(op::sirius_physical_operator& root);

/// A key column of one scan: its row groups, file by file.
struct key_column {
  scan_column column;
  std::string name;  ///< In the files.
  std::vector<std::string> files;
  std::vector<std::vector<key_row_group>> row_groups;
  std::int64_t rows = 0;
  /// Its row groups, by their first key, are ascending on it (ascending_row_groups).
  bool clustered = false;
};

/// @p c's row groups, when it is an INTEGER or BIGINT column of files with exact statistics on it.
[[nodiscard]] std::optional<key_column> describe_key_column(scan_column const& c,
                                                            scan_sources const& sources);

/**
 * @brief A Parquet scan's output column that a join or grouping uses and whose row groups do not
 * overlap on it, so the scan's batches are likely sorted on it.
 *
 * Row group statistics prove ranges, not order: the scan checks each batch and stamps the ones
 * sorted on the column with their ordering (data/batch_properties.hpp).
 */
struct scan_key_order {
  std::size_t output_column = 0;
  /// The scan's files that hold a non-NULL key, by their smallest key. The scan claims files in
  /// this order and coalesces them into batches in claim order, so a batch of several files is
  /// sorted too.
  std::vector<std::string> files;
};

/**
 * @brief Sets `key_order` on each Parquet scan of @p root that has a key column (scan_keys) whose
 * row groups are ascending on it. A scan split by key range (planner/key_range_split.hpp) gets
 * its split's column, ordering the row groups of its share; otherwise the key of the most rows. The
 * scan's batches take the key's bounds over the whole scan from plan_scan_column_bounds. Call after
 * plan_key_range_splits.
 *
 * @return The number of scans given a key order.
 */
std::size_t plan_scan_key_orders(op::sirius_physical_operator& root, scan_sources const& sources);

/// Bounds on a Parquet scan's output columns over every row group it reads, from their statistics.
struct scan_column_bounds {
  /// By output column; nullopt when unknown. A DECIMAL column's bounds are on its unscaled values.
  std::vector<std::optional<data::value_bounds>> columns;
  /// By output column: the cuDF scale of a DECIMAL column, which its bounds hold at only.
  std::vector<std::optional<std::int32_t>> scales;
};

/**
 * @brief Sets `column_bounds` on each Parquet scan of @p root with a signed integer, DATE or
 * DECIMAL output column whose row groups all have exact statistics. A scan split by key range is
 * bounded by the row groups of its share. Call after plan_key_range_splits.
 *
 * @return The number of scans given column bounds.
 */
std::size_t plan_scan_column_bounds(op::sirius_physical_operator& root,
                                    scan_sources const& sources);

}  // namespace sirius::planner
