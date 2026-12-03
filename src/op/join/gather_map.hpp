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
#include <cudf/types.hpp>

#include <rmm/device_uvector.hpp>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace sirius::op::join {

/// Most rows a cuDF column, and so a join gather or scatter map, can hold.
inline constexpr std::size_t max_gather_map_rows =
  static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max());

/**
 * @brief Narrow a join index-vector length to a cuDF row count.
 *
 * cuDF join APIs return their index vectors as `device_uvector`s whose length is a `size_t`, so a
 * join can emit more matches than a cuDF column can hold. Narrowing that length unchecked is not
 * safe: a count between 2^31 and 2^32 becomes negative and cuDF rejects it, but a count of 2^32
 * or more wraps to a small positive value, and a gather through that map silently drops rows.
 *
 * @param rows Length of the index vector.
 * @param what Operator named in the error message.
 * @return @p rows as a `cudf::size_type`.
 * @throws std::overflow_error if @p rows exceeds `max_gather_map_rows`.
 */
[[nodiscard]] inline cudf::size_type checked_gather_map_rows(std::size_t rows,
                                                             std::string_view what)
{
  if (rows > max_gather_map_rows) {
    throw std::overflow_error(std::string(what) + " produced " + std::to_string(rows) +
                              " matches in one task, more than the cuDF row-count limit of " +
                              std::to_string(max_gather_map_rows));
  }
  return static_cast<cudf::size_type>(rows);
}

/**
 * @brief View a join index vector as an INT32 cuDF gather or scatter map.
 *
 * @throws std::overflow_error if @p indices holds more than `max_gather_map_rows` entries.
 */
[[nodiscard]] inline cudf::column_view as_gather_map(
  rmm::device_uvector<cudf::size_type> const& indices, std::string_view what)
{
  return cudf::column_view(cudf::data_type(cudf::type_id::INT32),
                           checked_gather_map_rows(indices.size(), what),
                           indices.data(),
                           nullptr,
                           0,
                           0,
                           {});
}

}  // namespace sirius::op::join
