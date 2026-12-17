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

#include "op/window/carry.hpp"

#include <cucascade/data/data_batch.hpp>

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

namespace sirius {
class logical_type;

namespace op {

/// Arena bytes for a single allocation, including its alignment.
std::size_t window_allocation_bytes(std::size_t bytes);

/// The active input layout after restoring any compressed carriers.
struct window_workspace_column {
  cudf::data_type type;
  bool nullable;
  // For variable-width inputs the full column payload bounds a slice without reading offsets.
  std::size_t variable_bytes = 0;
  std::size_t offset_width   = sizeof(cudf::size_type);

  [[nodiscard]] std::size_t bytes(std::size_t rows) const;
};

struct window_workspace_layout {
  std::vector<window_workspace_column> columns;
  std::size_t restoration_bytes = 0;

  [[nodiscard]] std::size_t compacted_bytes(std::size_t rows) const;
};

window_workspace_layout describe_window_workspace(framed_window_plan const& plan,
                                                  std::span<logical_type const> schema,
                                                  cucascade::data_batch const& primary,
                                                  std::size_t rows);

struct window_scan_workspace {
  std::size_t peak;
  std::size_t retained;
};

window_scan_workspace estimate_window_scan(framed_window_plan const& plan,
                                           std::span<std::size_t const> requests,
                                           window_workspace_layout const& input,
                                           std::size_t rows,
                                           window_endpoint_side side);

/// The result remains charged to the arena after publication. The peak includes that result.
struct window_reply_workspace {
  std::size_t peak;
  std::size_t output;
};

window_reply_workspace estimate_range_reply(framed_window_plan const& plan,
                                            std::span<std::size_t const> requests,
                                            std::span<window_key_value const> carry,
                                            bool carry_predicate,
                                            std::size_t rows);

std::size_t estimate_window_state_bytes(framed_window_plan const& plan,
                                        std::span<std::size_t const> requests,
                                        std::size_t rows);

/// Lookup map, gathered states and copy scratch for one chunk of a contained group.
std::size_t estimate_local_window_lookup(framed_window_plan const& plan,
                                         std::span<std::size_t const> requests,
                                         std::size_t rows);

std::size_t estimate_local_window_range(framed_window_plan const& plan,
                                        std::span<std::size_t const> requests,
                                        window_workspace_layout const& input,
                                        std::size_t rows,
                                        window_endpoint_side side);

/// State columns and the peak while finalizing the SQL output recipes.
std::size_t estimate_window_finalization(framed_window_plan const& plan, std::size_t rows);

/// Find the largest fitting chunk using the arena bytes for its incremental allocations.
cudf::size_type fit_window_lookup_chunk(std::size_t budget,
                                        cudf::size_type rows,
                                        std::function<std::size_t(std::size_t)> const& bytes);

}  // namespace op
}  // namespace sirius
