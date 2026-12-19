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

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <cuda/memory_resource>
#include <cuda/stream>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace sirius::op::merge {

/**
 * @brief The sort keys of a k-way merge. All three vectors have one entry per key, in key order.
 */
struct merge_key_spec {
  std::vector<cudf::size_type> key_cols;  ///< indices into the window tables (fetched columns)
  std::vector<cudf::order> column_order;
  std::vector<cudf::null_order> null_precedence;
};

/**
 * @brief Result of one bounded_kway_merge call.
 */
struct bounded_merge_result {
  std::unique_ptr<cudf::table> output;    ///< exactly `target` rows, all window columns
  std::vector<cudf::size_type> consumed;  ///< per window; Σ consumed == output->num_rows()
};

/// Largest number of windows (fan-in k) one bounded_kway_merge call accepts.
inline constexpr std::size_t kMaxKwayMergeInputs = 4096;

/**
 * @brief Bounded k-way merge of sorted windows.
 *
 * Emits the first `target` rows of the stable merged order of k sorted windows (ties broken by
 * window index, then row), where target = min(max_rows, r_safe, Σ len) and
 * r_safe = min over windows with truncated[i] != 0 of (rank of window i's last row in the
 * combined order) + 1 (∞ if none is truncated). A window is "truncated" when its source run has
 * unread rows beyond it. All windows share one schema; every column (key or payload) must be
 * fixed-width or STRING, other types throw std::invalid_argument before any kernel runs.
 * Never materializes k·max_rows rows.
 *
 * A truncated window with no rows makes the target 0: the call emits nothing and consumes nothing,
 * so the caller must refill such a window before the round.
 *
 * With a STRING column the target is at most one row below the column size limit, whatever
 * max_rows is: the offsets of an output STRING column hold one entry more than its rows.
 *
 * Fan-in: at most kMaxKwayMergeInputs windows; more throw std::invalid_argument, so a caller with
 * a configurable fan-in must clamp it to this constant.
 *
 * Null counts: a window column's null_count() may be an upper bound of its real null count (it is
 * only exact when it is 0). The merge and the gather read the null mask of every row and never
 * rely on a non-zero count; a column without a null mask has no nulls. The output columns carry
 * exact null counts.
 *
 * Temporary device memory, from the current device resource and besides the 8-byte gather map
 * per output row: the co-ranks of every tile boundary, 4·k bytes per tile of 2,048 or 4,096
 * output rows, kept until the gather, and twice that again as scratch while the general co-rank
 * kernel runs (the one-warp kernel, at k <= 32 with a specialised key, needs none). That is
 * 12·k bytes per tile: under one byte per output row up to k = 170, and 24 bytes per row at
 * k = kMaxKwayMergeInputs with 2,048-row tiles. A caller that merges at a fan-in in the thousands
 * must count it in its budget.
 *
 * Host syncs: the call waits on the stream twice (for the target, then for one read-back of the
 * consumed counts together with the null counts and the STRING sizes of the output) and a third
 * time when the windows have a STRING column, plus one per STRING column whose output passes the
 * large-strings threshold; otherwise the number does not grow with k or with the number of
 * columns. Everything it queued on @p stream has run when it returns.
 *
 * @param windows The k sorted windows; each holds all fetched columns (keys and payload).
 * @param keys The key columns (indices into the window tables), their order and null precedence.
 * @param truncated One flag per window: non-zero when the window's source run has unread rows
 *        beyond it.
 * @param max_rows Upper bound on the rows emitted.
 * @param stream CUDA stream used for device memory operations and kernel launches.
 * @param mr Device memory resource used to allocate the output table.
 * @return The merged output and the number of rows consumed from the front of each window.
 */
bounded_merge_result bounded_kway_merge(std::span<const cudf::table_view> windows,
                                        const merge_key_spec& keys,
                                        std::span<const std::uint8_t> truncated,
                                        cudf::size_type max_rows,
                                        ::cuda::stream_ref stream,
                                        ::cuda::mr::device_resource_ref mr);

}  // namespace sirius::op::merge
