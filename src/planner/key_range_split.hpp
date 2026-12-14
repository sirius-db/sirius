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

#include "planner/parquet_scan_stats.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace sirius::op {
class sirius_physical_operator;
}  // namespace sirius::op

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
  /// A worker's row groups: per file it reads (an index into the scan's files), one byte range
  /// holding each row group's start offset. A row group that also holds keys of another worker's
  /// range is read by both, and a FILTER above the scan keeps each worker's keys.
  using share_t =
    std::vector<std::pair<std::size_t, std::vector<std::pair<std::uint64_t, std::uint64_t>>>>;
  /// Every worker's share, by worker, and the worker that planned the split.
  std::vector<share_t> shares;
  std::size_t worker = 0;

  /// This worker's share.
  [[nodiscard]] share_t const& share() const { return shares.at(worker); }
  /// Whether this worker reads the row group of file @p file starting at @p start_offset.
  [[nodiscard]] bool reads(std::size_t file, std::int64_t start_offset) const;
};

/// The keys of one worker's range: [lo, hi), each bound absent when unbounded, and NULLs.
struct key_range {
  std::optional<std::int64_t> lo;
  std::optional<std::int64_t> hi;
  bool nulls = false;
};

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

/**
 * @brief Splits the Parquet scans of @p root by key range where their rows are ascending on a key
 * (scan_keys) a join or grouping of the plan uses.
 *
 * A table is clustered on a key when its row groups, in key order whatever its files' order, are
 * ascending on it. For each key, world - 1 boundaries are taken from the row groups of the largest
 * table clustered on it that has at least world row groups, and every table of the key clustered on
 * it is split on them. A larger table not clustered on the key is not split: what joins it to a
 * split table is exchanged on the boundaries, and the split table stays. A scan of several keys is
 * split on the key of the most rows. Sets each split scan's `key_range` to its split, which holds
 * every worker's share.
 *
 * Every worker plans the same splits: they depend only on the plan and the files' footers.
 *
 * @return The splits, in an order every worker plans alike.
 */
std::vector<std::shared_ptr<key_range_split const>> plan_key_range_splits(
  op::sirius_physical_operator& root,
  std::size_t worker,
  std::size_t world,
  scan_sources const& sources);

}  // namespace sirius::planner
