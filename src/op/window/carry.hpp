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

namespace cucascade::memory {
class memory_space;
}

namespace sirius::pipeline {
class gpu_task_workspace;
}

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
                                                   cudf::table_view const& sorted_input,
                                                   ::cuda::stream_ref stream,
                                                   rmm::device_async_resource_ref mr);

/// Fold completed summaries in descriptor order. Each result excludes its own range.
std::vector<window_group_carries> scan_window_group_carries(
  window_key_spec const& keys,
  framed_window_plan const& plan,
  std::span<window_range_descriptor const> ranges);

/// Inclusive segmented states in original row order, indexed by plan request ID. Requests
/// outside request_indices and absent NaN flags have no column.
std::vector<std::unique_ptr<cudf::column>> scan_window_request_states(
  framed_window_plan const& plan,
  cudf::table_view const& active_input,
  detail::prepared_window_values const& values,
  std::span<std::size_t const> request_indices,
  window_endpoint_side side,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/// Gather one frame's states in wire order (request_indices, then rows in local_indices).
/// local_indices contains only resolved, in-range owner rows. Apply the exclusive carry
/// only to the owner's boundary group. The requester finalizes the SQL outputs.
std::unique_ptr<cudf::table> gather_window_endpoint_states(
  framed_window_plan const& plan,
  std::span<std::size_t const> request_indices,
  std::span<std::unique_ptr<cudf::column> const> scans,
  window_range_descriptor const& owner,
  window_group_carries const& carries,
  window_endpoint_side side,
  cudf::column_view local_indices,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/// Resolve a request chunk. Return its states and, for a general request, its requester
/// ordinals. Missing rows become empty frames at the requester. lookup_workspace is
/// the available reservation for merge scratch and the output indices.
std::unique_ptr<cudf::table> answer_window_range_fragment(
  framed_window_plan const& plan,
  std::span<std::size_t const> request_indices,
  std::span<std::unique_ptr<cudf::column> const> scans,
  window_range_descriptor const& owner,
  window_group_carries const& carries,
  window_endpoint_side side,
  cudf::column_view const& owner_span,
  cudf::column_view const& endpoints,
  cudf::size_type scan_begin,
  framed_window_plan::range_endpoint const& endpoint,
  cudf::size_type* routed_miss,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/// Copy owned states from an owner interval. A clipped interval carries one state and its length.
std::unique_ptr<cudf::table> copy_window_endpoint_interval(
  framed_window_plan const& plan,
  std::span<std::size_t const> requests,
  std::span<std::unique_ptr<cudf::column> const> scans,
  std::span<window_key_value const> carry,
  cudf::size_type first,
  cudf::size_type length,
  bool broadcast,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

std::unique_ptr<cudf::table> assemble_window_interval_replies(
  framed_window_plan const& plan,
  std::span<std::size_t const> requests,
  std::span<cudf::table_view const> replies,
  std::span<cudf::size_type const> offsets,
  cudf::size_type primary_rows,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  bool allow_broadcast = true);

/// Scan the only sorted range once and gather the displaced RANGE states in requester order.
std::unique_ptr<cudf::table> evaluate_local_window_range(
  framed_window_plan const& plan,
  cudf::table_view const& active,
  std::span<std::size_t const> requests,
  framed_window_plan::range_endpoint const& endpoint,
  window_endpoint_side side,
  pipeline::gpu_task_workspace const& workspace,
  cucascade::memory::memory_space const& space,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/// Evaluate the local part of one-sided current-row frames using segmented scans.
void evaluate_window_carry_scans(framed_window_plan const& plan,
                                 cudf::table_view const& active_input,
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
