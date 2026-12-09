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

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

#include <cucascade/data/data_batch.hpp>
#include <cucascade/data/data_repository.hpp>

#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace sirius::op {

/**
 * @brief Host representation of one partition or order key value.
 */
struct window_key_value {
  using payload_t = std::variant<std::monostate,  ///< NULL
                                 bool,            ///< BOOL8
                                 __int128_t,      ///< integers, decimals and timestamps
                                 float,           ///< FLOAT32
                                 double,          ///< FLOAT64
                                 std::string>;    ///< STRING

  cudf::data_type type{cudf::type_id::EMPTY};
  payload_t value{};

  [[nodiscard]] bool is_null() const noexcept
  {
    return std::holds_alternative<std::monostate>(value);
  }
  bool operator==(window_key_value const&) const = default;
};

using window_key_tuple = std::vector<window_key_value>;

/**
 * @brief Full window key layout: partition keys (`ASC NULLS FIRST`) followed by order keys.
 */
struct window_key_spec {
  std::vector<cudf::size_type> group_columns;
  window_order order;

  [[nodiscard]] std::size_t group_count() const noexcept { return group_columns.size(); }
  [[nodiscard]] std::size_t order_count() const noexcept { return order.columns.size(); }
  [[nodiscard]] std::size_t size() const noexcept
  {
    return group_columns.size() + order.columns.size();
  }
  [[nodiscard]] std::vector<cudf::size_type> columns() const;
  [[nodiscard]] cudf::order direction_at(std::size_t key_index) const;
  [[nodiscard]] cudf::null_order nulls_at(std::size_t key_index) const;
};

/// Compare two values of the same cuDF type using cuDF's sort and peer-equality rules.
[[nodiscard]] std::strong_ordering compare_window_key_value(window_key_value const& lhs,
                                                            window_key_value const& rhs,
                                                            cudf::order direction,
                                                            cudf::null_order nulls);

/// Whether two full key tuples belong to the same window partition.
[[nodiscard]] bool same_window_group(window_key_spec const& spec,
                                     window_key_tuple const& lhs,
                                     window_key_tuple const& rhs);

/// Lexicographical comparison over the full window key (partition keys ++ order keys).
[[nodiscard]] std::strong_ordering compare_window_keys(window_key_spec const& spec,
                                                       window_key_tuple const& lhs,
                                                       window_key_tuple const& rhs);

/// Construct the order-key value reached from non-NULL @p order_key by @p endpoint (`is_start`
/// names which side of the frame @p endpoint came from) under @p direction, saturating at the key
/// type's representable limits as cuDF's range search does.
[[nodiscard]] window_key_value offset_range_endpoint_value(
  window_key_value const& order_key,
  framed_window_plan::range_endpoint const& endpoint,
  bool is_start,
  cudf::order direction);

/// Decode one row of an unpacked host table view into a host key tuple.
[[nodiscard]] window_key_tuple extract_host_key_row(cudf::table_view host_keys,
                                                    cudf::size_type row);

/// Gather the first (`begin_row`) and last (`end_row - 1`) key rows of `[begin_row, end_row)` on
/// @p stream and decode them into host key tuples. Synchronizes @p stream.
[[nodiscard]] std::pair<window_key_tuple, window_key_tuple> extract_endpoint_keys(
  cudf::table_view sorted_table,
  std::span<cudf::size_type const> key_columns,
  cudf::size_type begin_row,
  cudf::size_type end_row,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/// Materialize a 1-row device table holding @p key for cuDF `lower_bound` / `upper_bound`.
[[nodiscard]] std::unique_ptr<cudf::table> make_key_needle_table(
  std::span<window_key_value const> key,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/**
 * @brief Host metadata for one non-empty merged range.
 */
struct window_range_descriptor {
  std::size_t position = 0;
  cudf::size_type rows = 0;
  std::size_t bytes    = 0;
  window_key_tuple first_key;
  window_key_tuple last_key;
};

/**
 * @brief Thread-safe host index populated by `WINDOW_INDEX` and finalized after the FULL barrier.
 */
class window_range_index {
 public:
  void record(window_range_descriptor descriptor);
  void finalize();

  [[nodiscard]] bool is_finalized() const noexcept;
  [[nodiscard]] std::span<window_range_descriptor const> descriptors() const;

 private:
  mutable std::mutex _mutex;
  std::map<std::size_t, window_range_descriptor> _pending;
  std::vector<window_range_descriptor> _finalized;
  bool _is_finalized = false;
};

/**
 * @brief One ordered segment around or at a cursor.
 *
 * For a whole-batch cursor, each finalized range descriptor is one segment. For a subdivided
 * cursor `[cursor_begin, cursor_end)` of primary batch `p`, batch `p` splits into up to three
 * segments (its prefix, the cursor itself, and its suffix).
 */
struct window_cursor_segment {
  std::size_t batch_index   = 0;
  cudf::size_type begin_row = 0;
  cudf::size_type end_row   = 0;
  std::size_t bytes         = 0;
  window_key_tuple first_key;
  window_key_tuple last_key;

  [[nodiscard]] cudf::size_type rows() const noexcept { return end_row - begin_row; }
};

/// Build the segment sequence for a whole-batch cursor at `descriptors[primary_index]`.
[[nodiscard]] std::pair<std::vector<window_cursor_segment>, std::size_t> build_cursor_segments(
  std::span<window_range_descriptor const> descriptors, std::size_t primary_index);

/**
 * @brief A slice request against one non-cursor segment.
 */
struct window_slice_request {
  struct whole_segment {};

  /// Exact sub-interval `[rel_begin, rel_end)` relative to the segment's `begin_row`.
  struct row_subrange {
    cudf::size_type rel_begin = 0;
    cudf::size_type rel_end   = 0;
  };

  /// Suffix (`suffix == true`) or prefix (`suffix == false`) of rows in `group_key` on a
  /// mixed-group segment, optionally capped to `max_rows` nearest the cursor.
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

  using kind_t = std::variant<whole_segment, row_subrange, group_boundary, key_range>;

  std::size_t segment_index = 0;
  kind_t kind{whole_segment{}};
};

/**
 * @brief Metadata for a single-group detached `ROWS` frame whose gap rows may be omitted.
 */
struct window_detached_rows_candidate {
  std::size_t frame_index   = 0;
  bool preceding            = true;
  std::size_t near_batch    = 0;
  cudf::size_type near_edge = 0;  ///< Exclusive end (preceding) or inclusive start (following).
};

/**
 * @brief Host-planned reach of all sibling frames for one cursor.
 */
struct planned_window_interval {
  std::vector<window_cursor_segment> segments;
  std::size_t cursor_segment = 0;
  std::vector<window_slice_request> requests;
  std::vector<window_detached_rows_candidate> detached_rows;
  /// Sorted unique batch indices (`0 .. descriptors.size() - 1`) touched, always including the
  /// primary batch.
  std::vector<std::size_t> claimed_batches;
  /// Conservative upper bound on total rows across cursor and all ghost slices before GPU trimming.
  std::size_t conservative_total_rows = 0;
};

/**
 * @brief Plan the ghost envelopes and conservative batch claims for one cursor.
 */
[[nodiscard]] planned_window_interval plan_window_interval(
  std::vector<window_cursor_segment> segments,
  std::size_t cursor_segment,
  framed_window_plan const& plan,
  bool allow_detached_rows = false);

/**
 * @brief One concrete non-empty slice `[begin_row, end_row)` of batch `batch_index`.
 */
struct window_resolved_slice {
  std::size_t batch_index   = 0;
  cudf::size_type begin_row = 0;
  cudf::size_type end_row   = 0;

  [[nodiscard]] cudf::size_type rows() const noexcept { return end_row - begin_row; }
  bool operator==(window_resolved_slice const&) const = default;
};

/**
 * @brief Merged concrete slices in source order, cursor placement, and any per-frame shifts.
 */
struct window_resolved_input {
  std::vector<window_resolved_slice> slices;
  cudf::size_type total_rows    = 0;
  cudf::size_type cursor_offset = 0;
  cudf::size_type cursor_rows   = 0;
  /// Per `plan.frames[i]`, the non-negative row count `H` omitted between cursor and envelope.
  std::vector<std::int64_t> detached_row_shifts;
};

/// Resolve boundary requests for a single batch `batch_index` against its device `table_view`,
/// returning merged non-overlapping `[begin_row, end_row)` slices (including the cursor slice when
/// `batch_index` is the primary batch).
[[nodiscard]] std::vector<window_resolved_slice> resolve_batch_slices_on_device(
  planned_window_interval const& planned,
  framed_window_plan const& plan,
  std::size_t batch_index,
  cudf::table_view batch_table,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr);

/// Finalize merged per-batch slices across all claimed batches into a `window_resolved_input`,
/// validating total row count against `cudf::size_type` max (`throws std::overflow_error` if
/// exceeded) and computing any detached-`ROWS` coordinate shifts.
[[nodiscard]] window_resolved_input finalize_resolved_window_slices(
  planned_window_interval const& planned,
  std::span<window_range_descriptor const> descriptors,
  framed_window_plan const& plan,
  std::vector<window_resolved_slice> ordered_slices);

/// Apply non-zero `detached_row_shifts` to a copy of @p plan for local cuDF evaluation.
[[nodiscard]] framed_window_plan apply_detached_row_shifts(
  framed_window_plan const& plan, std::span<std::int64_t const> detached_row_shifts);

/**
 * @brief Claimed handles for one primary window task.
 */
struct claimed_window_task {
  std::size_t primary_index = 0;
  std::shared_ptr<cucascade::data_batch> primary_batch;
  std::vector<std::pair<std::size_t, std::shared_ptr<cucascade::data_batch>>> neighbours;
};

/**
 * @brief Coordinates conservative repository claims across primary tasks so each repository
 * position is popped by its last claimant.
 */
class window_repository_claims {
 public:
  window_repository_claims(std::span<window_range_descriptor const> descriptors,
                           framed_window_plan const& plan,
                           bool allow_detached_rows = false);

  [[nodiscard]] std::size_t num_primaries() const noexcept { return _primaries.size(); }
  [[nodiscard]] std::size_t next_primary() const noexcept { return _next_primary; }
  [[nodiscard]] bool done() const noexcept { return _next_primary >= _primaries.size(); }

  /// Conservative batch indices claimed by `primary_index`.
  [[nodiscard]] std::span<std::size_t const> claimed_batches_for(std::size_t primary_index) const;

  /// Initial claim count computed for `batch_index`.
  [[nodiscard]] std::size_t initial_claim_count(std::size_t batch_index) const;

  /// Claim the next primary task's batches from @p repo (`get` while claims remain, `pop` on last).
  [[nodiscard]] std::optional<claimed_window_task> claim_next(cucascade::data_repository& repo);

 private:
  struct batch_entry {
    std::size_t position         = 0;
    std::size_t initial_claims   = 0;
    std::size_t remaining_claims = 0;
  };

  std::vector<batch_entry> _batches;
  std::vector<std::vector<std::size_t>> _primaries;
  std::size_t _next_primary = 0;
};

}  // namespace sirius::op
