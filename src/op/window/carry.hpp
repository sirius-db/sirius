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

#include "op/window/framed.hpp"
#include "op/window/key_value.hpp"

#include <span>
#include <vector>

namespace sirius::op {

struct window_range_descriptor;

enum class window_endpoint_side { prefix, suffix };

/// One intermediate value per aggregate request. Empty means no contributing fragment.
using window_carry_state = std::vector<window_key_value>;

struct window_boundary_states {
  window_carry_state first_group;
  window_carry_state last_group;
  cudf::size_type first_group_end  = 0;
  cudf::size_type last_group_begin = 0;
  window_carry_state first_peer;
  window_carry_state last_peer;
  cudf::size_type first_peer_end  = 0;
  cudf::size_type last_peer_begin = 0;
};

struct window_group_carries {
  window_carry_state preceding;
  window_carry_state following;
  window_carry_state preceding_peer;
  window_carry_state following_peer;
};

/// Whether the frame can evaluate using only local rows and boundary summaries.
bool can_use_window_carry(framed_window_plan::frame const& frame);

window_boundary_states summarize_window_boundaries(framed_window_plan const& plan,
                                                   window_range_descriptor const& range,
                                                   cudf::table_view sorted_input,
                                                   ::cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr);

/// Fold completed summaries in descriptor order. Each result excludes its own range.
std::vector<window_group_carries> scan_window_group_carries(
  window_key_spec const& keys,
  framed_window_plan const& plan,
  std::span<window_range_descriptor const> ranges);

/// Evaluate the local part of one-sided current-row frames using segmented scans.
void evaluate_window_carry_scans(framed_window_plan const& plan,
                                 cudf::table_view active_input,
                                 detail::prepared_window_values const& values,
                                 std::vector<std::unique_ptr<cudf::column>>& results,
                                 ::cuda::stream_ref stream,
                                 rmm::device_async_resource_ref mr);

void apply_window_group_carries(framed_window_plan const& plan,
                                window_range_descriptor const& range,
                                window_group_carries const& carries,
                                std::vector<std::unique_ptr<cudf::column>>& results,
                                ::cuda::stream_ref stream,
                                rmm::device_async_resource_ref mr);

}  // namespace sirius::op
