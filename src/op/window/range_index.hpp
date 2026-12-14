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

#include "duckdb/common/vector.hpp"
#include "helper/logical_type.hpp"
#include "op/window/framed.hpp"
#include "op/window/key_value.hpp"

#include <cudf/table/table_view.hpp>
#include <cudf/types.hpp>

#include <rmm/resource_ref.hpp>

#include <cuda/stream_ref>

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
 * @brief Active column projection and remapped framed window plan shared by ghost slicing and
 * window evaluation.
 */
struct active_framed_layout {
  std::vector<cudf::size_type> active_slots;
  std::vector<std::optional<cudf::data_type>> restore_active;
  framed_window_plan active_plan;
};

[[nodiscard]] active_framed_layout make_active_framed_layout(
  framed_window_plan const& plan, duckdb::vector<logical_type> const& prepared_types);

/// Construct the order-key bound reached from non-NULL @p order_key by @p endpoint (`is_start`
/// names which side of the frame @p endpoint came from) under @p direction.
/// Outward overflows saturate at the key type's representable limit; inward (displaced) overflows
/// past the far end of the domain return `std::nullopt` (no non-NULL row can match).
[[nodiscard]] std::optional<window_key_value> offset_range_endpoint_value(
  window_key_value const& order_key,
  framed_window_plan::range_endpoint const& endpoint,
  bool is_start,
  cudf::order direction);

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

/// Resolve a target's ghost requests against source batch `source_desc`'s device `batch_table`,
/// returning sorted, non-overlapping, non-empty `[begin_row, end_row)` intervals.
[[nodiscard]] std::vector<std::pair<cudf::size_type, cudf::size_type>>
resolve_batch_slices_on_device(window_range_descriptor const& source_desc,
                               std::span<window_slice_request::kind_t const> requests,
                               framed_window_plan const& plan,
                               cudf::table_view batch_table,
                               ::cuda::stream_ref stream,
                               rmm::device_async_resource_ref mr);

}  // namespace sirius::op
