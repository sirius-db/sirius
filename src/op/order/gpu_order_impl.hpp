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

#include "telemetry/data_batch_probe.hpp"

#include <cudf/cudf_utils.hpp>

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/data/data_batch.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <cstddef>
#include <memory>
#include <vector>

namespace sirius {

namespace telemetry {
class telemetry_context;
}  // namespace telemetry

namespace op {

/**
 * @brief Functionalities for running local order-by or top-n on a data batch.
 *
 * Require caller to have already upgraded input data batches into `gpu_table_representation`.
 */
class gpu_order_impl {
 public:
  /// The encoded sort is used while its working memory is at most 1/N of the memory space.
  static constexpr std::size_t kEncodedSortMaxSpaceFraction = 4;

  /**
   * @brief Perform local order-by on the input data batch.
   *
   * @param input The input data batch.
   * @param order_key_idx The columns to sort on.
   * @param column_order The desired sort order for each column.
   * @param null_precedence The desired order of null compared to other elements for each column.
   * Should have `order_idx.size() = column_order.size() = null_precedence.size()`.
   * @param projections The columns to construct output based on the sorted order.
   * @param stream CUDA stream used for device memory operations and kernel launches.
   * @param memory_space The memory space used to allocate memory for the output data batch.
   * @param telemetry_info Telemetry attached to the output data batch.
   * @param sort_key_encoding Whether string keys and multi-column keys are ordered by
   * `order::encoded_sorted_order()` (radix sorts over an encoding of the keys) instead of
   * `cudf::sorted_order()`. Both give a valid order of the same keys; the encoded one is stable.
   * Key shapes the encoded path does not take always use `cudf::sorted_order()`, and so does an
   * input whose encoded sort would need more than a quarter of @p memory_space
   * (`order::encoded_sort_working_bytes()`, 32 bytes per row).
   *
   * @return The output data batch.
   */
  static std::shared_ptr<cucascade::data_batch> local_order_by(
    const cucascade::read_only_data_batch& input,
    const std::vector<int>& order_key_idx,
    const std::vector<cudf::order>& column_order,
    const std::vector<cudf::null_order>& null_precedence,
    const std::vector<int>& projections,
    ::cuda::stream_ref stream,
    cucascade::memory::memory_space& memory_space,
    const telemetry::batch_telemetry_info& telemetry_info = {},
    bool sort_key_encoding                                = true);
};

}  // namespace op
}  // namespace sirius
