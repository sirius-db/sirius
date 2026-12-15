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

#include <cudf/types.hpp>

#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace sirius::op {

/**
 * @brief Fused tail of MERGE_SORT for full-key framed windows.
 *
 * While each non-empty merged range is GPU-resident, gathers its first and last full window keys
 * into the shared host `window_range_index`, then forwards the positioned batch unchanged to the
 * downstream `ORDERED` repository.
 */
class sirius_physical_window_index : public sirius_physical_operator {
 public:
  static constexpr SiriusPhysicalOperatorType TYPE = SiriusPhysicalOperatorType::WINDOW_INDEX;

  [[nodiscard]] sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::FIXED_ORDER;
  }

  sirius_physical_window_index(duckdb::vector<logical_type> types,
                               std::size_t estimated_cardinality,
                               window_key_spec key_spec,
                               std::vector<std::optional<cudf::data_type>> restore_key_types,
                               std::shared_ptr<window_range_index> range_index,
                               std::optional<framed_window_plan> carry_plan = std::nullopt);

  bool is_source() const override { return false; }
  bool is_sink() const override { return true; }

  std::unique_ptr<operator_data> execute(operator_data const& input_data,
                                         ::cuda::stream_ref stream) override;

  [[nodiscard]] std::shared_ptr<window_range_index> const& range_index() const noexcept
  {
    return _range_index;
  }

  [[nodiscard]] window_key_spec const& key_spec() const noexcept { return _key_spec; }

 private:
  window_key_spec _key_spec;
  std::vector<cudf::size_type> _key_columns;
  std::vector<std::optional<cudf::data_type>> _restore_key_types;
  std::shared_ptr<window_range_index> _range_index;
  std::optional<framed_window_plan> _carry_plan;
  bool _capture_range_extrema = false;
};

}  // namespace sirius::op
