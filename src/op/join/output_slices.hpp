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

#include <cudf/column/column_view.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>
#include <cudf/utilities/span.hpp>

#include <cuda/stream_ref>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sirius::op::join {

/**
 * @brief Cuts a join output into consecutive row slices of at most @p max_bytes each.
 *
 * Output row i gathers row `(*left_map)[i]` of @p left and row `(*right_map)[i]` of @p right; a
 * null map gathers nothing from its side, and an index outside the table (an unmatched row)
 * gathers a NULL row. A row's bytes are its `cudf::row_bit_count`, so a key that matches wide rows
 * is sized by those rows. A DICTIONARY32 column costs its codes per row, and every slice copies its
 * keys: when the keys and an average row fit in @p max_bytes, the rows get what the keys leave,
 * and otherwise half of @p max_bytes. Each slice takes rows from the previous cut while they fit; a
 * single row larger than the budget gets a slice of its own.
 *
 * @return Exclusive end rows of the slices, ascending; the last is the number of output rows.
 *         Empty when there are no output rows.
 */
[[nodiscard]] std::vector<cudf::size_type> plan_output_slices(cudf::table_view const& left,
                                                              cudf::column_view const* left_map,
                                                              cudf::table_view const& right,
                                                              cudf::column_view const* right_map,
                                                              std::size_t max_bytes,
                                                              ::cuda::stream_ref stream);

/**
 * @brief Cuts rows into consecutive pieces by their running totals: each piece takes rows from the
 *        previous cut while they add at most @p per_cut, and at least one row.
 *
 * A row larger than @p per_cut gets a piece of its own, so a piece holds more than @p per_cut only
 * when it is that one row.
 *
 * @param running Inclusive running totals of non-negative row weights.
 * @param per_cut The most a piece adds; values below one are treated as one.
 * @param stream CUDA stream for the device work; synchronized before returning.
 * @return Exclusive end rows of the pieces, ascending; the last is the number of rows. Empty when
 *         there are no rows.
 */
[[nodiscard]] std::vector<cudf::size_type> cut_running_totals(
  cudf::device_span<int64_t const> running, int64_t per_cut, ::cuda::stream_ref stream);

/**
 * @brief The number of leading probe rows whose join output fits in @p max_bytes, at least one.
 *
 * Output row i gathers row `probe_map[i]` of @p probe and row `other_map[i]` of @p other, sized
 * as plan_output_slices sizes them; every `probe_map` value is a row below @p num_probe_rows. Sums
 * each probe row's output and returns how many rows from the first fit, or @p num_probe_rows when
 * all of them do.
 *
 * The output counts the dictionary keys each of its slices copies: the slices plan_output_slices
 * cuts it into at @p slice_bytes, or one when @p slice_bytes is zero.
 *
 * @param other_gains_validity Whether gathering @p other gives each of its columns a validity
 *                             mask, as a LEFT join's NULL-padding gather does.
 * @param stream CUDA stream for the device work; synchronized before returning.
 */
[[nodiscard]] cudf::size_type fit_probe_rows(cudf::table_view const& probe,
                                             cudf::column_view const& probe_map,
                                             cudf::table_view const& other,
                                             cudf::column_view const& other_map,
                                             cudf::size_type num_probe_rows,
                                             std::size_t max_bytes,
                                             std::size_t slice_bytes,
                                             bool other_gains_validity,
                                             ::cuda::stream_ref stream);

}  // namespace sirius::op::join
