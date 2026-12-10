/*
 * Copyright 2025, Sirius Contributors.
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

#include "data/batch_properties.hpp"
#include "op/aggregate/carried_columns.hpp"
#include "telemetry/data_batch_probe.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/cudf_utils.hpp>
#include <cudf/types.hpp>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <memory>
#include <optional>
#include <vector>

namespace sirius {

namespace telemetry {
class telemetry_context;
}  // namespace telemetry

namespace op {

/**
 * @brief Functionalities for merging multiple data batches into a single one.
 *
 * Provide functionalities including:
 * - Concatenate multiple data batches;
 * - Merge aggregation over multiple data batches (presumably each input data batch is a local
 * aggregation result);
 * - Merge sort over multiple sorted data batches.
 *
 * Require caller to have already upgraded input data batches into `gpu_table_representation`.
 */
class gpu_merge_impl {
 public:
  /**
   * @brief Concatenate multiple data batches.
   *
   * @param input The input batches to be concatenated.
   * @param stream CUDA stream used for device memory operations and kernel launches.
   * @param memory_space The memory space used to allocate memory for the output data batch.
   *
   * @return The output data batch.
   */
  static std::shared_ptr<cucascade::data_batch> concat(
    const std::vector<cucascade::read_only_data_batch>& input,
    ::cuda::stream_ref stream,
    cucascade::memory::memory_space& memory_space,
    const telemetry::batch_telemetry_info& telemetry_info = {});

  /**
   * @brief Perform ungrouped merge aggregate on multiple data batches.
   *
   * @param input The input batches to be merged.
   * @param aggregates The aggregate functions, should have the same size as num input columns.
   * @param merge_nth_index When aggregates[i] == NTH_ELEMENT, the nth index to use (e.g. 0 for
   * first).
   * @param stream CUDA stream used for device memory operations and kernel launches.
   * @param memory_space The memory space used to allocate memory for the output data batch.
   *
   * @param first_row_counts Optional mapping from FIRST value columns to their input-row-count
   * columns. Partials with zero input rows are excluded without dropping real NULL values.
   *
   * @return The output data batch.
   */
  static std::shared_ptr<cucascade::data_batch> merge_ungrouped_aggregate(
    const std::vector<cucascade::read_only_data_batch>& input,
    const std::vector<cudf::aggregation::Kind>& aggregates,
    const std::vector<std::optional<cudf::size_type>>& merge_nth_index,
    ::cuda::stream_ref stream,
    cucascade::memory::memory_space& memory_space,
    const telemetry::batch_telemetry_info& telemetry_info               = {},
    const std::vector<std::optional<cudf::size_type>>& first_row_counts = {});

  /**
   * @brief Perform grouped merge aggregate on multiple data batches.
   * For each batch, the first `num_group_cols` are the group columns, followed by aggregate columns
   * corresponding to `aggregates`, followed by `num_carried` carried columns.
   *
   * @throw std::runtime_error if `input` has fewer than two batches, its width is not
   * `num_group_cols + aggregates.size() + num_carried`, or a position of `carried_order` is not
   * below `num_carried`
   *
   * @param input The input batches to be merged.
   * @param num_group_cols The number of group columns.
   * @param aggregates The aggregate functions.
   * @param num_carried The number of trailing carried columns. The output keeps one row per group
   * for them, all from the same input row: the first under `carried_order`, or an arbitrary row
   * when it is empty.
   * @param carried_order Row order that picks the carried row; its positions index the carried
   * columns.
   * @param stream CUDA stream used for device memory operations and kernel launches.
   * @param memory_space The memory space used to allocate memory for the output data batch.
   * @param telemetry_info Per-batch telemetry sink.
   * @param is_wide_integer_sum Parallel to `aggregates`: true for the SUM of a wide integer SUM
   *        or AVG (see is_wide_integer_sum), whose partials are INT64 or DECIMAL128 with scale 0.
   *        If any batch carries DECIMAL128, or the INT64 partials could overflow when summed
   *        (partial_sums_may_overflow), the column is merged over DECIMAL128 and the output column
   *        is DECIMAL128; otherwise it is merged and returned as INT64. An empty vector marks none.
   *
   * @param ordering_policy With `enabled`, partials that are each sorted on a unique first key
   *        (data::batch_properties) and whose key ranges meet at most at their ends are merged by
   *        regrouping only the rows of each meeting key, and the output carries its ordering.
   *
   * @return The output data batch, in the input's column layout.
   */
  static std::shared_ptr<cucascade::data_batch> merge_grouped_aggregate(
    const std::vector<cucascade::read_only_data_batch>& input,
    int num_group_cols,
    const std::vector<cudf::aggregation::Kind>& aggregates,
    int num_carried,
    const carried_row_order& carried_order,
    ::cuda::stream_ref stream,
    cucascade::memory::memory_space& memory_space,
    const telemetry::batch_telemetry_info& telemetry_info = {},
    const std::vector<bool>& is_wide_integer_sum          = {},
    data::batch_properties_policy ordering_policy         = {});

  /**
   * @brief Perform merge order-by on multiple data batches.
   *
   * @param input The input batches to be merged.
   * @param order_key_idx The columns to sort on.
   * @param column_order The desired sort order for each column.
   * @param null_precedence The desired order of null compared to other elements for each column.
   * Should have `order_idx.size() = column_order.size() = null_precedence.size()`, and the three
   * parameters should be consistent to the sorted order of each input batch.
   * @param stream CUDA stream used for device memory operations and kernel launches.
   * @param memory_space The memory space used to allocate memory for the output data batch.
   *
   * @return The output data batch.
   */
  static std::shared_ptr<cucascade::data_batch> merge_order_by(
    const std::vector<cucascade::read_only_data_batch>& input,
    const std::vector<int>& order_key_idx,
    const std::vector<cudf::order>& column_order,
    const std::vector<cudf::null_order>& null_precedence,
    ::cuda::stream_ref stream,
    cucascade::memory::memory_space& memory_space,
    const telemetry::batch_telemetry_info& telemetry_info = {});
};

}  // namespace op
}  // namespace sirius
