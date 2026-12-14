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

#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace sirius::op {

/**
 * @brief Task input for slicing ghost intervals out of one indexed sorted batch `source_index`.
 */
class window_ghost_slice_input final : public pipelineable_operator_data {
 public:
  window_ghost_slice_input(std::shared_ptr<cucascade::data_batch> batch, std::size_t source_index)
    : pipelineable_operator_data(
        std::vector<std::shared_ptr<cucascade::data_batch>>{std::move(batch)}),
      _source_index(source_index)
  {
  }

  [[nodiscard]] std::unique_ptr<pipelineable_operator_data> with_batches_preserving_rows(
    std::vector<std::shared_ptr<cucascade::data_batch>> batches) const override
  {
    if (batches.size() != 1) {
      throw std::invalid_argument("window_ghost_slice_input expects one batch");
    }
    auto out =
      std::make_unique<window_ghost_slice_input>(std::move(batches.front()), _source_index);
    out->adopt_row_identity(*this);
    return out;
  }

  [[nodiscard]] std::size_t source_index() const noexcept { return _source_index; }

 private:
  std::size_t _source_index;
};

/**
 * @brief Task output routing the primary batch and any active-column ghost slices to their target
 * `(partition_idx, position)` slots in the downstream `WINDOW` repository.
 */
class window_ghost_slice_output final : public pipelineable_operator_data {
 public:
  struct destination {
    std::size_t partition_idx = 0;
    std::size_t position      = 0;
  };

  window_ghost_slice_output(std::vector<std::shared_ptr<cucascade::data_batch>> batches,
                            std::vector<destination> destinations)
    : pipelineable_operator_data(std::move(batches)), _destinations(std::move(destinations))
  {
  }

  [[nodiscard]] std::unique_ptr<pipelineable_operator_data> with_batches_preserving_rows(
    std::vector<std::shared_ptr<cucascade::data_batch>> batches) const override
  {
    auto out = std::make_unique<window_ghost_slice_output>(std::move(batches), _destinations);
    out->adopt_row_identity(*this);
    return out;
  }

  [[nodiscard]] std::vector<destination> const& destinations() const noexcept
  {
    return _destinations;
  }

 private:
  std::vector<destination> _destinations;
};

/**
 * @brief Parallel producer of pre-trimmed active-column ghost slices for full-key framed windows.
 *
 * After `MERGE_SORT → WINDOW_INDEX` completes across a `FULL` barrier, finalizes the range index
 * once and inverts per-primary ghost envelopes into per-source-batch slice plans. Each task pops
 * one sorted batch `b`, forwards `b` to `(partition_idx = b, position = b)` for `WINDOW`, and
 * slices any active-column ghost intervals needed by neighbour primaries `p != b` into
 * `(partition_idx = p, position = b)`.
 */
class sirius_physical_window_ghost_slice : public sirius_physical_operator {
 public:
  static constexpr SiriusPhysicalOperatorType TYPE = SiriusPhysicalOperatorType::WINDOW_GHOST_SLICE;

  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }

  [[nodiscard]] bool declared_output_schema_is_runtime_schema() const noexcept override
  {
    // Emits the full-width primary batch alongside active-column-only ghost slices.
    return false;
  }

  sirius_physical_window_ghost_slice(duckdb::vector<logical_type> prepared_types,
                                     std::size_t estimated_cardinality,
                                     framed_window_plan plan,
                                     std::shared_ptr<window_range_index> range_index);

  bool is_source() const override { return true; }
  bool is_sink() const override { return true; }

  std::unique_ptr<operator_data> get_next_task_input_data() override;

  std::unique_ptr<operator_data> execute(operator_data const& input_data,
                                         ::cuda::stream_ref stream) override;

  void sink(operator_data const& output_data, ::cuda::stream_ref stream) override;

  [[nodiscard]] std::shared_ptr<window_range_index> const& range_index() const noexcept
  {
    return _range_index;
  }

 private:
  duckdb::vector<logical_type> _prepared_types;
  framed_window_plan _plan;
  active_framed_layout _active_layout;
  std::shared_ptr<window_range_index> _range_index;
  std::optional<std::vector<std::vector<window_target_slice_plan>>> _source_plans;
  std::size_t _next_source_index = 0;
};

}  // namespace sirius::op
