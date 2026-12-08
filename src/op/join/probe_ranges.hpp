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

#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/stream_ref>

#include <cstddef>
#include <vector>

namespace sirius::op::join {

/**
 * @brief Splits the probe rows of a join into consecutive ranges of about @p pairs_per_range
 * output pairs each.
 *
 * A range holds fewer than `pairs_per_range` pairs plus the pairs of its first row, so only a row
 * with more than `pairs_per_range` matches makes its range larger than the target.
 *
 * @param match_counts The output pairs of each probe row, such as the match counts of
 *                     `cudf::hash_join::inner_join_match_context`.
 * @param pairs_per_range The target pairs per range. Zero is treated as one.
 * @param stream CUDA stream for the device work; synchronized before returning.
 * @return The exclusive end row of each range, ascending, the last one being the number of probe
 *         rows. Empty when there are no probe rows.
 */
[[nodiscard]] std::vector<cudf::size_type> plan_probe_ranges(
  cudf::device_span<cudf::size_type const> match_counts,
  std::size_t pairs_per_range,
  ::cuda::stream_ref stream);

/**
 * @brief The average `cudf::row_bit_count` of @p table's rows in bytes, rounded up, counting a
 *        DICTIONARY32 column by its codes; zero for a table without rows or columns.
 */
[[nodiscard]] std::size_t average_row_bytes(cudf::table_view const& table,
                                            ::cuda::stream_ref stream);

}  // namespace sirius::op::join
