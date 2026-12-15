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

#include "op/sirius_physical_operator.hpp"
#include "op/window/range_index.hpp"

#include <atomic>
#include <limits>

namespace sirius::op {

// Slots reserve zero for the primary and [1, ranges] for bounded sibling ghosts.
inline constexpr std::size_t window_endpoint_chunk_stride =
  std::numeric_limits<cudf::size_type>::max();

// Estimated temporary bytes for RANGE lookup and the associated request/reply payloads.
std::size_t window_range_workspace_bytes(std::size_t bytes,
                                         std::size_t rows,
                                         framed_window_plan const& plan,
                                         std::span<std::size_t const> requests);

cudf::size_type window_range_batch_rows(std::size_t budget,
                                        std::size_t workspace,
                                        cudf::size_type rows);

struct displaced_window_frame {
  std::variant<framed_window_plan::range_endpoint, frame_row_offset> finite;
  window_endpoint_side side;
  std::size_t index;
};

/// Admit one displaced frame and any bounded siblings.
std::optional<displaced_window_frame> select_displaced_window_frame(framed_window_plan const& plan);

struct window_endpoint_position {
  std::size_t batch;
  cudf::size_type row;
};

[[nodiscard]] window_endpoint_position decode_window_endpoint_slot(std::size_t ranges,
                                                                   std::size_t slot);

/// Two FULL-barrier stages. Both forward each untouched primary at slot zero. The route
/// stage partitions finite keys into owner repositories and the reply stage sends states back
/// to requester repositories. Each non-primary slot identifies a source range and chunk.
class sirius_physical_window_endpoint final : public sirius_physical_operator {
 public:
  enum class phase { route, reply };

  sirius_physical_window_endpoint(duckdb::vector<logical_type> prepared_types,
                                  std::size_t estimated_cardinality,
                                  framed_window_plan plan,
                                  std::shared_ptr<window_range_index> ranges,
                                  displaced_window_frame frame,
                                  phase mode);

  bool is_source() const override { return true; }
  bool is_sink() const override { return true; }
  sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }
  bool declared_output_schema_is_runtime_schema() const noexcept override { return false; }

  std::unique_ptr<operator_data> get_next_task_input_data() override;
  std::unique_ptr<operator_data> execute(operator_data const&, ::cuda::stream_ref) override;
  void sink(operator_data const&, ::cuda::stream_ref) override;

  struct transfer_stats {
    std::size_t routed_bytes;
    std::size_t peak_chunk_bytes;
    std::size_t payloads;
    std::size_t remote_payloads;
    // Route work counts attempts, including retries. Search work is per workspace chunk.
    std::size_t owner_bounds_uploaded;
    std::size_t owner_bound_comparisons;
    std::size_t owner_bound_searches;
  };

  /// Total payload bytes published, and peak bytes handled by one chunk operation.
  [[nodiscard]] transfer_stats transfers() const noexcept;

 private:
  bool publish(std::shared_ptr<cucascade::data_batch> const& batch,
               std::size_t position,
               std::size_t partition);
  void observe_chunk(std::size_t bytes) noexcept;

  framed_window_plan _plan;
  std::shared_ptr<window_range_index> _ranges;
  displaced_window_frame _frame;
  std::optional<window_key_spec> _fragment_spec;
  phase _mode;
  std::size_t _next_range = 0;
  std::optional<std::vector<window_group_carries>> _carries;
  std::vector<std::vector<window_target_slice_plan>> _ghost_plans;
  std::vector<window_ordinal_range> _ordinals;
  std::atomic<std::size_t> _routed_bytes{0};
  std::atomic<std::size_t> _peak_chunk_bytes{0};
  std::atomic<std::size_t> _payloads{0};
  std::atomic<std::size_t> _remote_payloads{0};
  std::atomic<std::size_t> _owner_bounds_uploaded{0};
  std::atomic<std::size_t> _owner_bound_comparisons{0};
  std::atomic<std::size_t> _owner_bound_searches{0};
};

}  // namespace sirius::op
