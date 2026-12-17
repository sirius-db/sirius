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
#include "op/window/framed.hpp"
#include "op/window/key_value.hpp"

#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <algorithm>
#include <cstddef>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <variant>
#include <vector>

namespace sirius::op {

/**
 * @brief Host metadata for one non-empty merged range.
 */
struct window_range_descriptor {
  std::size_t position = 0;
  cudf::size_type rows = 0;
  std::size_t bytes    = 0;
  window_key_tuple first_key;
  window_key_tuple last_key;
  window_boundary_states boundary_states{};
  // Inner order keys of the first and last groups, needed only for multi-group
  // batches in the displaced RANGE pipeline.
  std::optional<std::pair<window_key_value, window_key_value>> inner_order_keys{};
};

/// A group spanning a batch cut contributes one fragment per batch it intersects.
struct window_range_fragment {
  std::size_t batch;
  cudf::size_type begin;
  cudf::size_type end;
  window_key_value first_order;
  window_key_value last_order;
  std::size_t sequence_begin;
  std::size_t sequence_end;
};

struct window_batch_fragments {
  cudf::size_type contained_begin;
  cudf::size_type contained_end;
  std::size_t fragment_begin;
  std::size_t fragment_end;
};

struct window_fragment_index {
  // Fragments are ordered by compact batch index and then by row.
  std::vector<window_range_fragment> fragments;
  std::vector<window_batch_fragments> batches;
};

[[nodiscard]] window_fragment_index index_window_fragments(
  std::span<window_range_descriptor const> ranges, window_key_spec const& spec);

/// Translate the signed frame delta into a key-space shift. A negative frame
/// delta moves inwards from the unbounded edge. The caller validates its magnitude.
inline __int128_t window_range_signed_shift(__int128_t delta,
                                            window_endpoint_side side,
                                            cudf::order direction)
{
  return (side == window_endpoint_side::prefix) == (direction == cudf::order::ASCENDING) ? delta
                                                                                         : -delta;
}

/// Find the crossing fragment containing an original batch row.
[[nodiscard]] window_range_fragment const* window_fragment_at(window_fragment_index const& index,
                                                              std::size_t batch,
                                                              cudf::size_type row);

struct window_range_request_domain {
  window_range_fragment const& source;
  window_range_fragment const& owner;
  bool self;
};

/// Recover the two spans from the positioned request slot and the shared index.
[[nodiscard]] window_range_request_domain decode_window_range_domain(
  std::span<window_range_descriptor const> ranges,
  window_fragment_index const& index,
  std::size_t source,
  std::size_t owner,
  cudf::size_type source_begin);

/// Decode a one-column request using its positioned domain. A self request
/// carries the length. Remote requests carry shifted or original order keys.
[[nodiscard]] cudf::size_type dense_window_range_request_rows(
  window_range_request_domain const& domain,
  cudf::size_type source_begin,
  cudf::table_view const& payload,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/// Device group labels by row and offsets by label for one already sorted batch.
struct window_group_spans {
  std::unique_ptr<cudf::column> labels;
  std::unique_ptr<cudf::column> offsets;
};

[[nodiscard]] window_group_spans make_window_group_spans(cudf::table_view const& group_keys,
                                                         ::cuda::stream_ref stream,
                                                         rmm::device_async_resource_ref mr);

/// Fuse shifting and the group-bounded search for non-null signed integer order keys.
[[nodiscard]] std::unique_ptr<cudf::column> try_lookup_shifted_window_group_endpoints(
  cudf::column_view const& owner,
  cudf::column_view const& requesters,
  window_group_spans const& groups,
  cudf::size_type requester_offset,
  cudf::size_type owner_offset,
  cudf::size_type missing_row,
  __int128_t delta,
  cudf::order direction,
  window_endpoint_side side,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  cudf::size_type* routed_miss = nullptr);

/// Return a scan-relative index for each hit. A routed lookup supplies a device
/// failure flag and must check it before the task completes.
[[nodiscard]] std::unique_ptr<cudf::column> resolve_shifted_window_range(
  cudf::column_view const& order,
  cudf::column_view const& requester_order,
  window_group_spans const& groups,
  cudf::size_type requester_offset,
  window_order const& key_order,
  framed_window_plan::range_endpoint const& endpoint,
  window_endpoint_side side,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  cudf::size_type owner_offset = 0,
  cudf::size_type* routed_miss = nullptr);

struct window_owner_requests {
  std::size_t owner;
  /// ROWS ordinal intervals or a one-column RANGE payload. RANGE uses first_primary_row.
  std::unique_ptr<cudf::table> rows;
  std::optional<cudf::size_type> first_primary_row = std::nullopt;
};

/// A source fragment searches only the consecutive owner edges reached by its extrema.
struct window_ordered_range_route {
  std::span<window_range_fragment const> owners;
  std::unique_ptr<cudf::column> bounds;
  framed_window_plan::range_endpoint endpoint;
  std::size_t host_comparisons;
};

/// Search the first and last cuts of a source against its group, returning the
/// inclusive candidate interval as a span and the number of host comparisons.
[[nodiscard]] std::pair<std::span<window_range_fragment const>, std::size_t>
prune_window_range_owners(window_fragment_index const& index,
                          window_range_fragment const& source,
                          window_key_spec const& spec,
                          framed_window_plan::range_endpoint const& endpoint,
                          window_endpoint_side side);

[[nodiscard]] window_ordered_range_route make_window_ordered_range_route(
  window_fragment_index const& index,
  window_range_fragment const& source,
  window_key_spec const& spec,
  framed_window_plan::range_endpoint const& endpoint,
  window_endpoint_side side,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

[[nodiscard]] std::vector<window_owner_requests> slice_window_range_requests(
  cudf::column_view const& order_keys,
  window_ordered_range_route const& route,
  std::size_t source,
  cudf::order direction,
  cudf::null_order nulls,
  window_endpoint_side side,
  cudf::size_type primary_offset,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

struct window_ordinal_range {
  std::int64_t first_row;
  std::int64_t preceding_group_rows;
  std::int64_t following_group_rows;
};

[[nodiscard]] std::vector<window_ordinal_range> index_window_ordinals(
  std::span<window_range_descriptor const> ranges, window_key_spec const& spec);

struct window_ordinal_request {
  std::size_t owner;
  cudf::size_type first_owner_row;
  cudf::size_type first_primary_row;
  cudf::size_type length;
  cudf::size_type step;
};

/// Map one primary chunk to contiguous endpoint intervals. Step zero repeats an outward
/// endpoint clipped to its partition edge. Inward endpoints outside the group are omitted.
[[nodiscard]] std::vector<window_ordinal_request> route_window_rows(
  std::span<window_ordinal_range const> index,
  std::size_t primary,
  std::span<cudf::size_type const> group_offsets,
  cudf::size_type begin,
  cudf::size_type end,
  frame_row_offset offset,
  window_endpoint_side side);

// Keep a conservative allowance for RANGE lookup until workspace sizing is revised.
inline constexpr std::size_t window_range_lookup_bytes_per_row = 24;

/**
 * @brief Thread-safe host index populated by `WINDOW_INDEX` and finalized after the FULL barrier.
 */
class window_range_index {
 public:
  void record(window_range_descriptor descriptor);
  void finalize(window_key_spec const* fragment_spec = nullptr);

  [[nodiscard]] bool is_finalized() const noexcept;
  [[nodiscard]] std::span<window_range_descriptor const> descriptors() const;
  [[nodiscard]] window_fragment_index const& fragments() const;

 private:
  mutable std::mutex _mutex;
  std::map<std::size_t, window_range_descriptor> _pending;
  std::vector<window_range_descriptor> _finalized;
  bool _is_finalized = false;
  std::optional<window_fragment_index> _fragments;
};

/**
 * @brief A ghost slice request against one non-primary source batch `source_batch`.
 */
struct window_slice_request {
  struct whole_batch {};

  /// Exact sub-interval `[begin_row, end_row)` on `source_batch`.
  struct row_subrange {
    cudf::size_type begin_row = 0;
    cudf::size_type end_row   = 0;
  };

  /// Suffix (`suffix == true`) or prefix (`suffix == false`) of rows in `group_key` on a
  /// mixed-group batch, optionally capped to `max_rows` nearest the target primary.
  struct group_boundary {
    window_key_tuple group_key;
    bool suffix = false;
    std::optional<cudf::size_type> max_rows;
  };

  /// Closed interval `[lower, upper]` within `group_key`. `nullopt` means that end of `group_key`.
  struct key_range {
    window_key_tuple group_key;
    std::optional<window_key_tuple> lower;
    std::optional<window_key_tuple> upper;
  };

  using kind_t = std::variant<whole_batch, row_subrange, group_boundary, key_range>;

  std::size_t source_batch = 0;
  kind_t kind{whole_batch{}};
};

/**
 * @brief Outgoing ghost requests from one source batch to a single target primary partition.
 */
struct window_target_slice_plan {
  std::size_t target_primary = 0;
  std::vector<window_slice_request::kind_t> requests;
};

/// Plan all ghost slice requests needed by `descriptors[primary_index]` from other batches.
[[nodiscard]] std::vector<window_slice_request> plan_primary_ghost_requests(
  std::span<window_range_descriptor const> descriptors,
  std::size_t primary_index,
  framed_window_plan const& plan);

/// Invert per-primary ghost requests into per-source-batch slice plans (`result[source_batch]`).
[[nodiscard]] std::vector<std::vector<window_target_slice_plan>> build_source_ghost_plans(
  std::span<window_range_descriptor const> descriptors, framed_window_plan const& plan);

/// Resolve a target's ghost requests against source batch `source_desc`'s active device projection
/// `active_batch_table` (`raw_table.select(plan.input_columns)`), returning sorted,
/// non-overlapping, non-empty `[begin_row, end_row)` intervals.
[[nodiscard]] std::vector<std::pair<cudf::size_type, cudf::size_type>>
resolve_batch_slices_on_device(window_range_descriptor const& source_desc,
                               std::span<window_slice_request::kind_t const> requests,
                               framed_window_plan const& plan,
                               cudf::table_view const& active_batch_table,
                               ::cuda::stream_ref stream,
                               rmm::device_async_resource_ref mr);

}  // namespace sirius::op
