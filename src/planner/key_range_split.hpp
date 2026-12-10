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

/**
 * @brief A Parquet table split across workers by ranges of one key column instead of by byte range.
 *
 * Every table split on the same boundaries holds the rows of one key on one worker, so a join or
 * grouping on that key needs no exchange between them (`distribute_plan`).
 */
struct key_range_split {
  /// Scans with one id are split on the same boundaries.
  std::uint32_t id = 0;
  /// The key's column name in the files, and its position in the scan's output.
  std::string column;
  std::size_t output_column = 0;
  /// world - 1 ascending keys. Worker i holds the keys in [boundaries[i - 1], boundaries[i]), the
  /// first range unbounded below and the last above, and worker 0 every NULL key.
  std::vector<std::int64_t> boundaries;
  /// This worker's row groups: per file it reads (an index into the scan's files), one byte range
  /// holding each row group's start offset. A row group that also holds keys of another worker's
  /// range is read by both, and a FILTER above the scan keeps this worker's keys.
  std::vector<std::pair<std::size_t, std::vector<std::pair<std::uint64_t, std::uint64_t>>>> share;
};

/// A row group's statistics on a key column.
struct key_row_group {
  std::int64_t min          = 0;
  std::int64_t max          = 0;
  std::int64_t rows         = 0;
  bool may_have_nulls       = true;
  std::int64_t start_offset = 0;
};

/// The keys of one worker's range: [lo, hi), each bound absent when unbounded, and NULLs.
struct key_range {
  std::optional<std::int64_t> lo;
  std::optional<std::int64_t> hi;
  bool nulls = false;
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

/**
 * @brief world - 1 boundaries cutting @p row_groups, in key order, into ranges of about equal
 * rows. Each is the min of the row group where a range starts, so only a row group that shares its
 * first key with the one before it holds keys of two ranges.
 */
[[nodiscard]] std::vector<std::int64_t> key_range_boundaries(
  std::span<key_row_group const> row_groups, std::size_t world);

/// The keys worker @p worker holds under @p boundaries.
[[nodiscard]] key_range worker_key_range(std::span<std::int64_t const> boundaries,
                                         std::size_t worker);

/// Whether row group @p rg may hold a key of @p range.
[[nodiscard]] bool overlaps(key_row_group const& rg, key_range const& range);

/// Where plan_key_range_splits gets a scan's files and a file's footer.
struct key_range_sources {
  /// A scan's files in the order its lowering lists them; empty for a scan that is not split.
  std::function<std::vector<std::string>(op::sirius_physical_table_scan&)> files;
  std::function<std::shared_ptr<cudf::io::parquet::FileMetaData const>(std::string const&)> footer;
  /// Whether a pinned table serves these files; its scan's batches carry the pin's ordering. Null
  /// when nothing is pinned.
  std::function<bool(std::span<std::string const>)> pinned;
};

/// The local files of a `read_parquet` or `parquet_scan`, and their footers from @p scan_manager.
[[nodiscard]] key_range_sources parquet_key_range_sources(
  scan_manager::sirius_scan_manager& scan_manager);

/**
 * @brief Splits the Parquet scans of @p root by key range where their rows are ascending on a key
 * a join or grouping of the plan uses.
 *
 * Scan columns equated by a hash join's condition, through filters, projections, joins and
 * groupings, form one key. A table is clustered on a key when its row groups, in key order
 * whatever its files' order, are ascending on it. For each key whose largest table is clustered on
 * it, world - 1 boundaries are taken from that table's row groups, and every table of the key
 * clustered on it too is split on them. A scan of several keys is split on the key of the most
 * rows. Sets each split scan's `key_range` to this worker's share.
 *
 * Every worker plans the same splits: they depend only on the plan and the files' footers.
 *
 * @return The splits, in an order every worker plans alike.
 */
std::vector<std::shared_ptr<key_range_split const>> plan_key_range_splits(
  op::sirius_physical_operator& root,
  std::size_t worker,
  std::size_t world,
  key_range_sources const& sources);

/**
 * @brief A Parquet scan's output column that a join or grouping uses and whose row groups do not
 * overlap on it, so the scan's batches are likely sorted on it.
 *
 * Row group statistics prove ranges, not order: the scan checks each batch and stamps the ones
 * sorted on the column with their ordering (data/batch_properties.hpp).
 */
struct scan_key_order {
  std::size_t output_column = 0;
  /// Bounds on the column over every row group the scan reads.
  std::int64_t min = 0;
  std::int64_t max = 0;
  /// The scan's files that hold a non-NULL key, by their smallest key. The scan claims files in
  /// this order and coalesces them into batches in claim order, so a batch of several files is
  /// sorted too.
  std::vector<std::string> files;
};

/**
 * @brief Sets `key_order` on each Parquet scan of @p root that has a key column, as
 * plan_key_range_splits finds them, whose row groups are ascending on it. A scan split by key range
 * gets its split's column, bounded by the row groups of its share; otherwise the key of the most
 * rows. Call after plan_key_range_splits.
 *
 * @return The number of scans given a key order.
 */
std::size_t plan_scan_key_orders(op::sirius_physical_operator& root,
                                 key_range_sources const& sources);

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
                                    key_range_sources const& sources);

}  // namespace sirius::planner
