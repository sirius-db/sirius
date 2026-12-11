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

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <cstddef>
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
                                                              ::cuda::stream_ref stream,
                                                              rmm::device_async_resource_ref mr);

}  // namespace sirius::op::join
