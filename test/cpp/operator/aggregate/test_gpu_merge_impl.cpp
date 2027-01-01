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

#include "../operator_type_traits.hpp"
#include "catch.hpp"
#include "data/data_batch_utils.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "op/aggregate/carried_columns.hpp"
#include "op/aggregate/gpu_aggregate_impl.hpp"
#include "op/cudf_sort_order.hpp"
#include "op/merge/gpu_merge_impl.hpp"
#include "op/order/gpu_order_impl.hpp"
#include "operator/operator_test_utils.hpp"
#include "operator/operator_type_traits.hpp"
#include "scan/test_utils.hpp"
#include "utils/data_utils.hpp"
#include "utils/utils.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/lists/lists_column_view.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/bit.hpp>

#include <cucascade/memory/memory_space.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <tuple>
#include <type_traits>
#include <variant>

using namespace sirius;
using namespace cucascade;
using namespace cucascade::memory;
using namespace sirius::op;

namespace {

/**
 * @brief Get a shared memory space that persists across all test cases.
 *
 * Uses static initialization to create the memory manager only once,
 * avoiding repeated CUDA memory pool creation/destruction which can
 * crash the CUDA driver.
 */
memory_space* get_shared_mem_space()
{
  static auto manager = initialize_memory_manager();
  return manager->get_memory_space(Tier::GPU, 0);
}

/**
 * @brief Container for data batches.
 *
 * Groups related batches together for convenience. In the new cucascade API,
 * locking is managed via RAII read_only_data_batch / mutable_data_batch accessors
 * rather than explicit processing handles.
 */
struct batches_with_handles {
  std::vector<std::shared_ptr<data_batch>> batches;
};

batches_with_handles create_batches_with_random_data(
  const int num_batches,
  const std::vector<int>& num_rows,
  const std::vector<cudf::data_type>& column_types,
  const std::vector<std::optional<std::pair<int, int>>>& ranges,
  memory_space& mem_space)
{
  batches_with_handles result;
  for (int i = 0; i < num_batches; ++i) {
    auto table = create_cudf_table_with_random_data(num_rows[i],
                                                    column_types,
                                                    ranges,
                                                    cudf::get_default_stream(),
                                                    mem_space.get_default_allocator());
    auto batch = sirius::make_data_batch(std::move(table),
                                         mem_space,
                                         cudf::get_default_stream(),
                                         sirius::telemetry::batch_telemetry_info{});
    result.batches.push_back(std::move(batch));
  }
  return result;
}

void validate_concat(const std::vector<std::shared_ptr<data_batch>>& input_batches,
                     data_batch& output)
{
  std::vector<cudf::table_view> input_table_views;
  int expected_num_rows = 0;
  for (const auto& input_batch : input_batches) {
    input_table_views.push_back(sirius::get_cudf_table_view(*input_batch));
    expected_num_rows += input_table_views.back().num_rows();
  }
  cudf::table_view output_table_view = sirius::get_cudf_table_view(output);

  REQUIRE(expected_num_rows == output_table_view.num_rows());
  REQUIRE(input_table_views[0].num_columns() == output_table_view.num_columns());

  for (int c = 0; c < output_table_view.num_columns(); ++c) {
    REQUIRE(input_table_views[0].column(c).type().id() == output_table_view.column(c).type().id());
    if (expected_num_rows == 0) { continue; }

    switch (output_table_view.column(c).type().id()) {
      case cudf::type_id::INT32: {
        std::vector<int32_t> actual_data(expected_num_rows), expected_data(expected_num_rows);
        cudaMemcpy(actual_data.data(),
                   output_table_view.column(c).data<int32_t>(),
                   sizeof(int32_t) * expected_num_rows,
                   cudaMemcpyDeviceToHost);
        int num_input_copied = 0;
        for (const auto& input_table_view : input_table_views) {
          cudaMemcpy(expected_data.data() + num_input_copied,
                     input_table_view.column(c).data<int32_t>(),
                     sizeof(int32_t) * input_table_view.num_rows(),
                     cudaMemcpyDeviceToHost);
          num_input_copied += input_table_view.num_rows();
        }
        for (int r = 0; r < expected_num_rows; ++r) {
          REQUIRE(expected_data[r] == actual_data[r]);
        }
        break;
      }
      case cudf::type_id::STRING: {
        std::vector<cudf::size_type> actual_offsets(expected_num_rows + 1);
        cudf::strings_column_view str_col(output_table_view.column(c));
        cudaMemcpy(actual_offsets.data(),
                   str_col.offsets().data<cudf::size_type>(),
                   (expected_num_rows + 1) * sizeof(cudf::size_type),
                   cudaMemcpyDeviceToHost);
        std::vector<char> actual_data(actual_offsets.back());
        cudaMemcpy(actual_data.data(),
                   str_col.chars_begin(cudf::get_default_stream()),
                   actual_offsets.back(),
                   cudaMemcpyDeviceToHost);

        std::vector<cudf::size_type> expected_offsets{0};
        std::vector<char> expected_data(actual_data.size());
        for (size_t i = 0; i < input_batches.size(); ++i) {
          if (input_table_views[i].num_rows() == 0) { continue; }
          std::vector<cudf::size_type> input_offsets(input_table_views[i].num_rows() + 1);
          str_col = cudf::strings_column_view(input_table_views[i].column(c));
          cudaMemcpy(input_offsets.data(),
                     str_col.offsets().data<cudf::size_type>(),
                     (input_table_views[i].num_rows() + 1) * sizeof(cudf::size_type),
                     cudaMemcpyDeviceToHost);
          int curr_last_offset = expected_offsets.back();
          for (int r = 1; r <= input_table_views[i].num_rows(); ++r) {
            expected_offsets.push_back(curr_last_offset + input_offsets[r]);
          }
          cudaMemcpy(expected_data.data() + curr_last_offset,
                     str_col.chars_begin(cudf::get_default_stream()),
                     input_offsets.back(),
                     cudaMemcpyDeviceToHost);
        }

        for (int r = 0; r <= expected_num_rows; ++r) {
          REQUIRE(expected_offsets[r] == actual_offsets[r]);
        }
        for (size_t i = 0; i < expected_data.size(); ++i) {
          REQUIRE(expected_data[i] == actual_data[i]);
        }
        break;
      }
      default: throw std::runtime_error("Unsupported cudf::data_type in `validate_concat()`");
    }
  }
}

}  // namespace

TEST_CASE("Concatenate multiple data batches", "[operator][merge_concat]")
{
  auto* mem_space = get_shared_mem_space();
  REQUIRE(mem_space);

  constexpr int num_batches           = 10;
  constexpr size_t num_rows_per_batch = 100;
  std::vector<int> num_input_rows(num_batches, num_rows_per_batch);
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::STRING}};

  // Create batches with processing handles (replaces old pin() calls)
  auto input = create_batches_with_random_data(
    num_batches, num_input_rows, column_types, {column_types.size(), std::nullopt}, *mem_space);
  std::vector<read_only_data_batch> ro_batches;
  for (auto& b : input.batches) {
    ro_batches.push_back(b->to_read_only());
  }
  auto output_batch = gpu_merge_impl::concat(ro_batches, cudf::get_default_stream(), *mem_space);
  ro_batches.clear();
  validate_concat(input.batches, *output_batch);
}

TEST_CASE("Concatenate multiple data batches with different size", "[operator][merge_concat]")
{
  auto* mem_space           = get_shared_mem_space();
  constexpr int num_batches = 10;
  std::vector<int> num_input_rows;
  for (int i = 0; i < num_batches; ++i) {
    num_input_rows.push_back((i + 1) * 10);
  }
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::STRING}};

  auto input = create_batches_with_random_data(
    num_batches, num_input_rows, column_types, {column_types.size(), std::nullopt}, *mem_space);
  std::vector<read_only_data_batch> ro_batches;
  for (auto& b : input.batches) {
    ro_batches.push_back(b->to_read_only());
  }
  auto output_batch = gpu_merge_impl::concat(ro_batches, cudf::get_default_stream(), *mem_space);
  ro_batches.clear();
  validate_concat(input.batches, *output_batch);
}

TEST_CASE("Concatenate with invalid input", "[operator][merge_concat]")
{
  auto* mem_space                     = get_shared_mem_space();
  constexpr int num_batches           = 1;
  constexpr size_t num_rows_per_batch = 100;
  std::vector<int> num_input_rows(num_batches, num_rows_per_batch);
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::STRING}};

  // Invalid input: less than two input batches
  auto input = create_batches_with_random_data(
    num_batches, num_input_rows, column_types, {column_types.size(), std::nullopt}, *mem_space);
  {
    std::vector<read_only_data_batch> ro;
    for (auto& b : input.batches) {
      ro.push_back(b->to_read_only());
    }
    REQUIRE_THROWS_AS(gpu_merge_impl::concat(ro, cudf::get_default_stream(), *mem_space),
                      std::runtime_error);
  }
}

TEST_CASE("Concatenate multiple data batches but no input rows", "[operator][merge_concat]")
{
  auto* mem_space                     = get_shared_mem_space();
  constexpr int num_batches           = 10;
  constexpr size_t num_rows_per_batch = 0;
  std::vector<int> num_input_rows(num_batches, num_rows_per_batch);
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::STRING}};

  auto input = create_batches_with_random_data(
    num_batches, num_input_rows, column_types, {column_types.size(), std::nullopt}, *mem_space);
  std::vector<read_only_data_batch> ro_batches;
  for (auto& b : input.batches) {
    ro_batches.push_back(b->to_read_only());
  }
  auto output_batch = gpu_merge_impl::concat(ro_batches, cudf::get_default_stream(), *mem_space);
  ro_batches.clear();
  validate_concat(input.batches, *output_batch);
}

TEST_CASE("Concatenate mixed empty and non-empty data batches", "[operator][merge_concat]")
{
  auto* mem_space           = get_shared_mem_space();
  constexpr int num_batches = 10;
  std::vector<int> num_input_rows;
  for (int i = 0; i < num_batches; ++i) {
    num_input_rows.push_back(i % 2 == 1 ? 0 : (i + 1) * 10);
  }
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::STRING}};

  auto input = create_batches_with_random_data(
    num_batches, num_input_rows, column_types, {column_types.size(), std::nullopt}, *mem_space);
  std::vector<read_only_data_batch> ro_batches;
  for (auto& b : input.batches) {
    ro_batches.push_back(b->to_read_only());
  }
  auto output_batch = gpu_merge_impl::concat(ro_batches, cudf::get_default_stream(), *mem_space);
  ro_batches.clear();
  validate_concat(input.batches, *output_batch);
}

namespace {

batches_with_handles create_batches_with_local_ungrouped_agg_result(
  const int num_batches,
  const std::vector<int>& num_base_input_rows,
  const std::vector<cudf::data_type>& column_types,
  const std::vector<cudf::aggregation::Kind>& aggregates,
  memory_space& mem_space)
{
  // Base input batches (with processing handles)
  auto base_input = create_batches_with_random_data(
    num_batches, num_base_input_rows, column_types, {column_types.size(), std::nullopt}, mem_space);

  // Compute local ungrouped aggregates
  batches_with_handles result;
  std::vector<int> aggregate_idx(aggregates.size());
  for (size_t i = 0; i < aggregates.size(); ++i) {
    aggregate_idx[i] = i;
  }
  for (int i = 0; i < num_batches; ++i) {
    auto ro_batch = base_input.batches[i]->to_read_only();
    auto batch    = gpu_aggregate_impl::local_ungrouped_aggregate(
      ro_batch, aggregates, aggregate_idx, cudf::get_default_stream(), mem_space);
    result.batches.push_back(std::move(batch));
  }
  return result;
}

template <typename T>
void validate_ungrouped_aggregate_numeric(const std::vector<cudf::table_view>& input_table_views,
                                          cudf::table_view output_table_view,
                                          const std::vector<cudf::aggregation::Kind>& aggregates,
                                          int c)
{
  // Handle the case where there is no input
  int num_valid_input_rows = 0;
  for (const auto& input_table_view : input_table_views) {
    const auto& col = input_table_view.column(c);
    num_valid_input_rows += input_table_view.num_rows() - col.null_count();
  }
  if (num_valid_input_rows == 0) {
    REQUIRE(output_table_view.column(c).null_count() == 1);
    return;
  }

  // Compare result
  T actual_result;
  cudaMemcpy(
    &actual_result, output_table_view.column(c).data<T>(), sizeof(T), cudaMemcpyDeviceToHost);
  std::vector<T> input_data_without_nulls;
  for (const auto& input_table_view : input_table_views) {
    std::vector<T> input_data(input_table_view.num_rows());
    cudaMemcpy(input_data.data(),
               input_table_view.column(c).data<T>(),
               sizeof(T) * input_table_view.num_rows(),
               cudaMemcpyDeviceToHost);
    auto* d_null_mask = input_table_view.column(c).null_mask();
    if (d_null_mask == nullptr) {
      input_data_without_nulls.insert(
        input_data_without_nulls.end(), input_data.begin(), input_data.end());
    } else {
      std::vector<cudf::bitmask_type> h_null_mask(
        cudf::bitmask_allocation_size_bytes(input_table_view.num_rows()) /
        sizeof(cudf::bitmask_type));
      cudaMemcpy(h_null_mask.data(),
                 d_null_mask,
                 h_null_mask.size() * sizeof(cudf::bitmask_type),
                 cudaMemcpyDeviceToHost);
      for (int r = 0; r < input_table_view.num_rows(); ++r) {
        if (cudf::bit_is_set(h_null_mask.data(), r)) {
          input_data_without_nulls.push_back(input_data[r]);
        }
      }
    }
  }

  switch (aggregates[c]) {
    case cudf::aggregation::Kind::MIN: {
      T expected_result =
        *std::min_element(input_data_without_nulls.begin(), input_data_without_nulls.end());
      REQUIRE(expected_result == actual_result);
      break;
    }
    case cudf::aggregation::Kind::MAX: {
      T expected_result =
        *std::max_element(input_data_without_nulls.begin(), input_data_without_nulls.end());
      REQUIRE(expected_result == actual_result);
      break;
    }
    case cudf::aggregation::Kind::SUM:
    case cudf::aggregation::Kind::COUNT_ALL:
    case cudf::aggregation::Kind::COUNT_VALID: {
      int64_t expected_result = std::accumulate(
        input_data_without_nulls.begin(), input_data_without_nulls.end(), int64_t{0});
      REQUIRE(expected_result == actual_result);
      break;
    }
    default: break;
  }
}

void validate_ungrouped_aggregate(const std::vector<std::shared_ptr<data_batch>>& input_batches,
                                  data_batch& output,
                                  const std::vector<cudf::aggregation::Kind>& aggregates)
{
  std::vector<cudf::table_view> input_table_views;
  for (const auto& input_batch : input_batches) {
    input_table_views.push_back(sirius::get_cudf_table_view(*input_batch));
  }
  cudf::table_view output_table_view = sirius::get_cudf_table_view(output);

  REQUIRE(output_table_view.num_rows() == 1);

  for (int c = 0; c < output_table_view.num_columns(); ++c) {
    REQUIRE(output_table_view.column(c).type().id() == input_table_views[0].column(c).type().id());

    switch (output_table_view.column(c).type().id()) {
      case cudf::type_id::INT32: {
        validate_ungrouped_aggregate_numeric<int32_t>(
          input_table_views, output_table_view, aggregates, c);
        break;
      }
      case cudf::type_id::INT64: {
        validate_ungrouped_aggregate_numeric<int64_t>(
          input_table_views, output_table_view, aggregates, c);
        break;
      }
      default:
        throw std::runtime_error(
          "Unsupported cudf::data_type in `validate_ungrouped_aggregate()`: " +
          std::to_string(static_cast<int>(output_table_view.column(c).type().id())));
    }
  }
}

}  // namespace

TEST_CASE("List merge retains elements from both partial batches", "[operator][list]")
{
  auto const grouped = GENERATE(false, true);
  CAPTURE(grouped);
  auto& space       = *get_shared_mem_space();
  auto const stream = cudf::get_default_stream();
  auto const mr     = space.get_default_allocator();

  auto make_partial = [&](int64_t value) {
    std::vector<std::unique_ptr<cudf::column>> columns;
    if (grouped) {
      auto const key = cudf::numeric_scalar<int64_t>{7, true, stream, mr};
      columns.push_back(cudf::make_column_from_scalar(key, 1, stream, mr));
    }
    auto const element = cudf::numeric_scalar<int64_t>{value, true, stream, mr};
    auto child         = cudf::make_column_from_scalar(element, 1, stream, mr);
    auto const list    = cudf::list_scalar{std::move(*child), true, stream, mr};
    columns.push_back(cudf::make_column_from_scalar(list, 1, stream, mr));
    return sirius::make_data_batch(
      std::make_unique<cudf::table>(std::move(columns)), space, stream, {});
  };

  auto first  = make_partial(10);
  auto second = make_partial(20);
  std::vector<read_only_data_batch> partials;
  partials.push_back(first->to_read_only());
  partials.push_back(second->to_read_only());

  auto output =
    grouped ? gpu_merge_impl::merge_grouped_aggregate(
                partials, 1, {cudf::aggregation::Kind::COLLECT_LIST}, 0, {}, stream, space)
            : gpu_merge_impl::merge_ungrouped_aggregate(
                partials, {cudf::aggregation::Kind::MERGE_LISTS}, {std::nullopt}, stream, space);

  auto const result = sirius::get_cudf_table_view(*output);
  REQUIRE(result.num_rows() == 1);
  auto const list = cudf::lists_column_view{result.column(grouped ? 1 : 0)};
  REQUIRE(list.null_count() == 0);
  auto const child = list.child();
  REQUIRE(child.size() == 2);
  REQUIRE(child.null_count() == 0);
  std::array<int64_t, 2> values;
  REQUIRE(
    cudaMemcpyAsync(
      values.data(), child.data<int64_t>(), sizeof(values), cudaMemcpyDeviceToHost, stream.get()) ==
    cudaSuccess);
  stream.sync();
  std::sort(values.begin(), values.end());
  REQUIRE(values == std::array<int64_t, 2>{10, 20});
}

TEST_CASE("Ungrouped merge aggregate of min/max/count/sum", "[operator][merge_ungrouped_agg]")
{
  auto* mem_space                                = get_shared_mem_space();
  constexpr int num_batches                      = 10;
  constexpr size_t num_base_input_rows_per_batch = 100;
  std::vector<int> num_base_input_rows(num_batches, num_base_input_rows_per_batch);
  std::vector<cudf::data_type> column_types       = {cudf::data_type{cudf::type_id::INT32},
                                                     cudf::data_type{cudf::type_id::INT64},
                                                     cudf::data_type{cudf::type_id::INT32},
                                                     cudf::data_type{cudf::type_id::INT64}};
  std::vector<cudf::aggregation::Kind> aggregates = {cudf::aggregation::Kind::MIN,
                                                     cudf::aggregation::Kind::MAX,
                                                     cudf::aggregation::Kind::COUNT_ALL,
                                                     cudf::aggregation::Kind::SUM};

  auto input = create_batches_with_local_ungrouped_agg_result(
    num_batches, num_base_input_rows, column_types, aggregates, *mem_space);
  std::vector<std::optional<cudf::size_type>> merge_nth_index(aggregates.size(), std::nullopt);
  std::vector<read_only_data_batch> ro_batches;
  for (auto& b : input.batches) {
    ro_batches.push_back(b->to_read_only());
  }
  auto output_batch = gpu_merge_impl::merge_ungrouped_aggregate(
    ro_batches, aggregates, merge_nth_index, cudf::get_default_stream(), *mem_space);
  ro_batches.clear();
  validate_ungrouped_aggregate(input.batches, *output_batch, aggregates);
}

TEST_CASE("Ungrouped merge aggregate with invalid input", "[operator][merge_ungrouped_agg]")
{
  auto* mem_space                                = get_shared_mem_space();
  int num_batches                                = 1;
  constexpr size_t num_base_input_rows_per_batch = 100;
  std::vector<int> num_base_input_rows(num_batches, num_base_input_rows_per_batch);
  std::vector<cudf::data_type> column_types       = {cudf::data_type{cudf::type_id::INT32}};
  std::vector<cudf::aggregation::Kind> aggregates = {cudf::aggregation::Kind::SUM};

  // Invalid input: less than two input batches
  auto input = create_batches_with_local_ungrouped_agg_result(
    num_batches, num_base_input_rows, column_types, aggregates, *mem_space);
  std::vector<std::optional<cudf::size_type>> merge_nth_index(aggregates.size(), std::nullopt);
  {
    std::vector<read_only_data_batch> ro;
    for (auto& b : input.batches) {
      ro.push_back(b->to_read_only());
    }
    REQUIRE_THROWS_AS(gpu_merge_impl::merge_ungrouped_aggregate(
                        ro, aggregates, merge_nth_index, cudf::get_default_stream(), *mem_space),
                      std::runtime_error);
  }

  // Invalid input: mismatch between num columns and num aggregations
  num_batches         = 10;
  num_base_input_rows = std::vector<int>(num_batches, num_base_input_rows_per_batch);
  auto input2         = create_batches_with_local_ungrouped_agg_result(
    num_batches, num_base_input_rows, column_types, aggregates, *mem_space);
  aggregates.push_back(cudf::aggregation::Kind::SUM);
  merge_nth_index.push_back(std::nullopt);
  {
    std::vector<read_only_data_batch> ro;
    for (auto& b : input2.batches) {
      ro.push_back(b->to_read_only());
    }
    REQUIRE_THROWS_AS(gpu_merge_impl::merge_ungrouped_aggregate(
                        ro, aggregates, merge_nth_index, cudf::get_default_stream(), *mem_space),
                      std::runtime_error);
  }
}

TEST_CASE("Ungrouped merge aggregate with empty local aggregate results",
          "[operator][merge_ungrouped_agg]")
{
  auto* mem_space                                = get_shared_mem_space();
  constexpr int num_batches                      = 10;
  constexpr size_t num_base_input_rows_per_batch = 0;
  std::vector<int> num_base_input_rows(num_batches, num_base_input_rows_per_batch);
  std::vector<cudf::data_type> column_types       = {cudf::data_type{cudf::type_id::INT32},
                                                     cudf::data_type{cudf::type_id::INT64},
                                                     cudf::data_type{cudf::type_id::INT32},
                                                     cudf::data_type{cudf::type_id::INT64}};
  std::vector<cudf::aggregation::Kind> aggregates = {cudf::aggregation::Kind::MIN,
                                                     cudf::aggregation::Kind::MAX,
                                                     cudf::aggregation::Kind::COUNT_ALL,
                                                     cudf::aggregation::Kind::SUM};

  auto input = create_batches_with_local_ungrouped_agg_result(
    num_batches, num_base_input_rows, column_types, aggregates, *mem_space);
  std::vector<std::optional<cudf::size_type>> merge_nth_index(aggregates.size(), std::nullopt);
  std::vector<read_only_data_batch> ro_batches;
  for (auto& b : input.batches) {
    ro_batches.push_back(b->to_read_only());
  }
  auto output_batch = gpu_merge_impl::merge_ungrouped_aggregate(
    ro_batches, aggregates, merge_nth_index, cudf::get_default_stream(), *mem_space);
  ro_batches.clear();
  validate_ungrouped_aggregate(input.batches, *output_batch, aggregates);
}

TEST_CASE("Ungrouped merge aggregate with mixed empty and non-empty local aggregate results",
          "[operator][merge_ungrouped_agg]")
{
  auto* mem_space           = get_shared_mem_space();
  constexpr int num_batches = 10;
  std::vector<int> num_base_input_rows;
  for (int i = 0; i < num_batches; ++i) {
    num_base_input_rows.push_back(i % 2 == 1 ? 0 : (i + 1) * 10);
  }
  std::vector<cudf::data_type> column_types       = {cudf::data_type{cudf::type_id::INT32},
                                                     cudf::data_type{cudf::type_id::INT64},
                                                     cudf::data_type{cudf::type_id::INT32},
                                                     cudf::data_type{cudf::type_id::INT64}};
  std::vector<cudf::aggregation::Kind> aggregates = {cudf::aggregation::Kind::MIN,
                                                     cudf::aggregation::Kind::MAX,
                                                     cudf::aggregation::Kind::COUNT_ALL,
                                                     cudf::aggregation::Kind::SUM};

  auto input = create_batches_with_local_ungrouped_agg_result(
    num_batches, num_base_input_rows, column_types, aggregates, *mem_space);
  std::vector<std::optional<cudf::size_type>> merge_nth_index(aggregates.size(), std::nullopt);
  std::vector<read_only_data_batch> ro_batches;
  for (auto& b : input.batches) {
    ro_batches.push_back(b->to_read_only());
  }
  auto output_batch = gpu_merge_impl::merge_ungrouped_aggregate(
    ro_batches, aggregates, merge_nth_index, cudf::get_default_stream(), *mem_space);
  ro_batches.clear();
  validate_ungrouped_aggregate(input.batches, *output_batch, aggregates);
}

namespace {

batches_with_handles create_batches_with_local_grouped_agg_result(
  const int num_batches,
  const std::vector<int>& num_base_input_rows,
  const std::vector<cudf::data_type>& column_types,
  const std::vector<int>& group_idx,
  const std::vector<cudf::aggregation::Kind>& aggregates,
  const std::vector<int>& aggregate_idx,
  memory_space& mem_space)
{
  // Base input batches, make group key value ranges small
  std::vector<std::optional<std::pair<int, int>>> ranges(column_types.size(), std::nullopt);
  for (int group_col_id : group_idx) {
    ranges[group_col_id] = {0, 3};
  }
  auto base_input = create_batches_with_random_data(
    num_batches, num_base_input_rows, column_types, ranges, mem_space);

  // Compute local grouped aggregates
  batches_with_handles result;
  for (int i = 0; i < num_batches; ++i) {
    auto ro_batch = base_input.batches[i]->to_read_only();
    auto batch    = gpu_aggregate_impl::local_grouped_aggregate(ro_batch,
                                                             group_idx,
                                                             aggregates,
                                                             aggregate_idx,
                                                                {},
                                                                {},
                                                                {},
                                                             cudf::get_default_stream(),
                                                             mem_space);
    result.batches.push_back(std::move(batch));
  }

  return result;
}

void copy_data_to_host(cudf::table_view table, std::vector<std::vector<int64_t>>& h_data)
{
  for (int c = 0; c < table.num_columns(); ++c) {
    const auto& col = table.column(c);
    switch (col.type().id()) {
      case cudf::type_id::INT32: {
        std::vector<int32_t> h_buf(table.num_rows());
        cudaMemcpy(h_buf.data(),
                   col.data<int32_t>(),
                   sizeof(int32_t) * table.num_rows(),
                   cudaMemcpyDeviceToHost);
        for (auto val : h_buf) {
          h_data[c].push_back(val);
        }
        break;
      }
      case cudf::type_id::INT64: {
        std::vector<int64_t> h_buf(table.num_rows());
        cudaMemcpy(h_buf.data(),
                   col.data<int64_t>(),
                   sizeof(int64_t) * table.num_rows(),
                   cudaMemcpyDeviceToHost);
        for (auto val : h_buf) {
          h_data[c].push_back(val);
        }
        break;
      }
      default:
        throw std::runtime_error("Unsupported cudf::data_type in `copy_data_to_host()`: " +
                                 std::to_string(static_cast<int>(col.type().id())));
    }
  }
}

void validate_grouped_aggregate(const std::vector<std::shared_ptr<data_batch>>& input_batches,
                                data_batch& output,
                                int num_group_cols,
                                const std::vector<cudf::aggregation::Kind>& aggregates)
{
  std::vector<cudf::table_view> input_table_views;
  for (const auto& input_batch : input_batches) {
    input_table_views.push_back(sirius::get_cudf_table_view(*input_batch));
  }
  cudf::table_view output_table_view = sirius::get_cudf_table_view(output);

  // Compute expected results
  std::vector<std::vector<int64_t>> h_input_data(input_table_views[0].num_columns());
  for (const auto& table : input_table_views) {
    copy_data_to_host(table, h_input_data);
  }
  std::vector<std::map<std::vector<int64_t>, int64_t>> expected(aggregates.size());
  for (size_t r = 0; r < h_input_data[0].size(); ++r) {
    std::vector<int64_t> group_key;
    for (int c = 0; c < num_group_cols; ++c) {
      group_key.push_back(h_input_data[c][r]);
    }
    for (size_t i = 0; i < aggregates.size(); ++i) {
      int64_t val = h_input_data[num_group_cols + i][r];
      switch (aggregates[i]) {
        case cudf::aggregation::Kind::MIN: {
          if (!expected[i].contains(group_key)) {
            expected[i][group_key] = val;
          } else {
            expected[i][group_key] = std::min(expected[i][group_key], val);
          }
          break;
        }
        case cudf::aggregation::Kind::MAX: {
          if (!expected[i].contains(group_key)) {
            expected[i][group_key] = val;
          } else {
            expected[i][group_key] = std::max(expected[i][group_key], val);
          }
          break;
        }
        case cudf::aggregation::Kind::SUM:
        case cudf::aggregation::Kind::COUNT_ALL:
        case cudf::aggregation::Kind::COUNT_VALID: {
          expected[i][group_key] += val;
          break;
        }
        default: break;
      }
    }
  }

  // Get actual results
  std::vector<std::vector<int64_t>> actual(output_table_view.num_columns());
  copy_data_to_host(output_table_view, actual);

  // Check results
  REQUIRE(static_cast<size_t>(output_table_view.num_rows()) == expected[0].size());
  REQUIRE(static_cast<size_t>(output_table_view.num_columns()) ==
          static_cast<size_t>(num_group_cols) + aggregates.size());
  for (int r = 0; r < output_table_view.num_rows(); ++r) {
    std::vector<int64_t> group_key;
    for (int c = 0; c < num_group_cols; ++c) {
      group_key.push_back(actual[c][r]);
    }
    for (size_t i = 0; i < aggregates.size(); ++i) {
      int64_t actual_val   = actual[num_group_cols + i][r];
      int64_t expected_val = expected[i][group_key];
      REQUIRE(actual_val == expected_val);
    }
  }
}

}  // namespace

TEST_CASE("Grouped merge aggregate of min/max/count/sum", "[operator][merge_grouped_agg]")
{
  auto* mem_space                                = get_shared_mem_space();
  constexpr int num_batches                      = 10;
  constexpr size_t num_base_input_rows_per_batch = 100;
  std::vector<int> num_base_input_rows(num_batches, num_base_input_rows_per_batch);
  std::vector<cudf::data_type> column_types       = {cudf::data_type{cudf::type_id::INT32},
                                                     cudf::data_type{cudf::type_id::INT64},
                                                     cudf::data_type{cudf::type_id::INT32},
                                                     cudf::data_type{cudf::type_id::INT64},
                                                     cudf::data_type{cudf::type_id::INT32},
                                                     cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> group_idx                      = {0, 1};
  std::vector<cudf::aggregation::Kind> aggregates = {cudf::aggregation::Kind::MIN,
                                                     cudf::aggregation::Kind::MAX,
                                                     cudf::aggregation::Kind::COUNT_ALL,
                                                     cudf::aggregation::Kind::SUM};
  std::vector<int> aggregate_idx                  = {2, 3, 4, 5};

  auto input = create_batches_with_local_grouped_agg_result(num_batches,
                                                            num_base_input_rows,
                                                            column_types,
                                                            group_idx,
                                                            aggregates,
                                                            aggregate_idx,
                                                            *mem_space);
  std::vector<read_only_data_batch> ro_batches;
  for (auto& b : input.batches) {
    ro_batches.push_back(b->to_read_only());
  }
  auto output_batch = gpu_merge_impl::merge_grouped_aggregate(
    ro_batches, group_idx.size(), aggregates, 0, {}, cudf::get_default_stream(), *mem_space);
  ro_batches.clear();
  validate_grouped_aggregate(input.batches, *output_batch, group_idx.size(), aggregates);
}

TEST_CASE("Grouped merge aggregate with invalid input", "[operator][merge_grouped_agg]")
{
  auto* mem_space                                = get_shared_mem_space();
  int num_batches                                = 1;
  constexpr size_t num_base_input_rows_per_batch = 100;
  std::vector<int> num_base_input_rows(num_batches, num_base_input_rows_per_batch);
  std::vector<cudf::data_type> column_types       = {cudf::data_type{cudf::type_id::INT32},
                                                     cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> group_idx                      = {0};
  std::vector<cudf::aggregation::Kind> aggregates = {cudf::aggregation::Kind::MIN};

  // Invalid input: no input batch
  {
    std::vector<read_only_data_batch> ro;
    REQUIRE_THROWS_AS(
      gpu_merge_impl::merge_grouped_aggregate(
        ro, group_idx.size(), aggregates, 0, {}, cudf::get_default_stream(), *mem_space),
      std::runtime_error);
  }

  // Invalid input: mismatch between num columns, num_groups, and num aggregations
  num_batches         = 10;
  num_base_input_rows = std::vector<int>(num_batches, num_base_input_rows_per_batch);
  auto input2         = create_batches_with_local_ungrouped_agg_result(
    num_batches, num_base_input_rows, column_types, aggregates, *mem_space);
  group_idx.push_back(1);
  {
    std::vector<read_only_data_batch> ro;
    for (auto& b : input2.batches) {
      ro.push_back(b->to_read_only());
    }
    REQUIRE_THROWS_AS(
      gpu_merge_impl::merge_grouped_aggregate(
        ro, group_idx.size(), aggregates, 0, {}, cudf::get_default_stream(), *mem_space),
      std::runtime_error);
  }
}

TEST_CASE("Grouped merge aggregate with empty local aggregate results",
          "[operator][merge_grouped_agg]")
{
  auto* mem_space                                = get_shared_mem_space();
  constexpr int num_batches                      = 10;
  constexpr size_t num_base_input_rows_per_batch = 0;
  std::vector<int> num_base_input_rows(num_batches, num_base_input_rows_per_batch);
  std::vector<cudf::data_type> column_types       = {cudf::data_type{cudf::type_id::INT32},
                                                     cudf::data_type{cudf::type_id::INT64},
                                                     cudf::data_type{cudf::type_id::INT32},
                                                     cudf::data_type{cudf::type_id::INT64},
                                                     cudf::data_type{cudf::type_id::INT32},
                                                     cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> group_idx                      = {0, 1};
  std::vector<cudf::aggregation::Kind> aggregates = {cudf::aggregation::Kind::MIN,
                                                     cudf::aggregation::Kind::MAX,
                                                     cudf::aggregation::Kind::COUNT_ALL,
                                                     cudf::aggregation::Kind::SUM};
  std::vector<int> aggregate_idx                  = {2, 3, 4, 5};

  auto input = create_batches_with_local_grouped_agg_result(num_batches,
                                                            num_base_input_rows,
                                                            column_types,
                                                            group_idx,
                                                            aggregates,
                                                            aggregate_idx,
                                                            *mem_space);
  std::vector<read_only_data_batch> ro_batches;
  for (auto& b : input.batches) {
    ro_batches.push_back(b->to_read_only());
  }
  auto output_batch = gpu_merge_impl::merge_grouped_aggregate(
    ro_batches, group_idx.size(), aggregates, 0, {}, cudf::get_default_stream(), *mem_space);
  ro_batches.clear();
  validate_grouped_aggregate(input.batches, *output_batch, group_idx.size(), aggregates);
}

TEST_CASE("Grouped merge aggregate with mixed empty and non-empty local aggregate results",
          "[operator][merge_grouped_agg]")
{
  auto* mem_space           = get_shared_mem_space();
  constexpr int num_batches = 10;
  std::vector<int> num_base_input_rows;
  for (int i = 0; i < num_batches; ++i) {
    num_base_input_rows.push_back(i % 2 == 1 ? 0 : (i + 1) * 10);
  }
  std::vector<cudf::data_type> column_types       = {cudf::data_type{cudf::type_id::INT32},
                                                     cudf::data_type{cudf::type_id::INT64},
                                                     cudf::data_type{cudf::type_id::INT32},
                                                     cudf::data_type{cudf::type_id::INT64},
                                                     cudf::data_type{cudf::type_id::INT32},
                                                     cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> group_idx                      = {0, 1};
  std::vector<cudf::aggregation::Kind> aggregates = {cudf::aggregation::Kind::MIN,
                                                     cudf::aggregation::Kind::MAX,
                                                     cudf::aggregation::Kind::COUNT_ALL,
                                                     cudf::aggregation::Kind::SUM};
  std::vector<int> aggregate_idx                  = {2, 3, 4, 5};

  auto input = create_batches_with_local_grouped_agg_result(num_batches,
                                                            num_base_input_rows,
                                                            column_types,
                                                            group_idx,
                                                            aggregates,
                                                            aggregate_idx,
                                                            *mem_space);
  std::vector<read_only_data_batch> ro_batches;
  for (auto& b : input.batches) {
    ro_batches.push_back(b->to_read_only());
  }
  auto output_batch = gpu_merge_impl::merge_grouped_aggregate(
    ro_batches, group_idx.size(), aggregates, 0, {}, cudf::get_default_stream(), *mem_space);
  ro_batches.clear();
  validate_grouped_aggregate(input.batches, *output_batch, group_idx.size(), aggregates);
}

namespace {

std::shared_ptr<data_batch> make_int64_batch(std::vector<std::vector<int64_t>> const& columns,
                                             memory_space& mem_space)
{
  auto const stream = cudf::get_default_stream();
  std::vector<std::unique_ptr<cudf::column>> device_columns;
  for (auto const& values : columns) {
    device_columns.push_back(
      sirius::test::vector_to_cudf_column<sirius::test::operator_utils::gpu_type_traits<int64_t>>(
        values, stream, mem_space.get_default_allocator()));
  }
  return sirius::make_data_batch(std::make_unique<cudf::table>(std::move(device_columns)),
                                 mem_space,
                                 stream,
                                 sirius::telemetry::batch_telemetry_info{});
}

/// One any-row selector over carried positions `[0, num_carried)`.
std::vector<carried_selector> any_row(cudf::size_type num_carried)
{
  carried_selector selector;
  selector.positions.resize(static_cast<std::size_t>(num_carried));
  std::iota(selector.positions.begin(), selector.positions.end(), cudf::size_type{0});
  return {selector};
}

/// One selector over carried positions `[0, num_carried)` under @p order, skipping rows whose
/// carried @p eligibility column is not true.
std::vector<carried_selector> one_selector(cudf::size_type num_carried,
                                           carried_row_order order,
                                           std::optional<cudf::size_type> eligibility = {})
{
  auto selectors                    = any_row(num_carried);
  selectors[0].order                = std::move(order);
  selectors[0].eligibility_position = eligibility;
  return selectors;
}

/// Columns `[k, w, a, b]` over three keys, with `a % 10 == k`, `b == -a` and `a` distinct across
/// every row starting at `first_row`: a carried `(a, b)` pair names its group and a single row.
std::vector<std::vector<int64_t>> make_carried_columns(int num_rows, int first_row)
{
  std::vector<std::vector<int64_t>> columns(4);
  for (int r = 0; r < num_rows; ++r) {
    int64_t const k = r % 3;
    int64_t const a = k + 10 * static_cast<int64_t>(first_row + r);
    columns[0].push_back(k);
    columns[1].push_back(r);
    columns[2].push_back(a);
    columns[3].push_back(-a);
  }
  return columns;
}

/// Checks a `[k, sum(w), a, b]` result: one row per key, the expected sum, and a carried pair from
/// one row of that key's group.
void validate_carried_output(data_batch& output, std::map<int64_t, int64_t> const& expected_sums)
{
  cudf::table_view output_table_view = sirius::get_cudf_table_view(output);
  REQUIRE(output_table_view.num_columns() == 4);
  REQUIRE(static_cast<std::size_t>(output_table_view.num_rows()) == expected_sums.size());

  std::vector<std::vector<int64_t>> actual(4);
  copy_data_to_host(output_table_view, actual);
  std::set<int64_t> seen_keys;
  for (int r = 0; r < output_table_view.num_rows(); ++r) {
    auto const k = actual[0][r];
    CHECK(seen_keys.insert(k).second);
    CHECK(actual[1][r] == expected_sums.at(k));
    CHECK(actual[2][r] % 10 == k);
    CHECK(actual[2][r] + actual[3][r] == 0);
  }
}

}  // namespace

TEST_CASE("Carried row selector keeps its identity when another request follows it",
          "[operator][merge_grouped_agg][distinct]")
{
  auto* space       = get_shared_mem_space();
  auto const stream = cudf::get_default_stream();
  auto const mr     = space->get_default_allocator();
  auto input =
    make_int64_batch({{2, 1, 2, 1}, {200, 100, 201, 101}, {-200, -100, -201, -101}}, *space);
  auto const input_view = sirius::get_cudf_table_view(*input);
  std::vector<cudf::groupby::aggregation_request> requests;

  bool const preceding_request        = GENERATE(false, true);
  auto const append_auxiliary_request = [&] {
    cudf::groupby::aggregation_request request;
    request.values = input_view.column(1);
    request.aggregations.push_back(cudf::make_max_aggregation<cudf::groupby_aggregation>());
    requests.push_back(std::move(request));
  };
  if (preceding_request) { append_auxiliary_request(); }
  auto const carried = any_row(2).front();
  auto selector      = sirius::op::detail::append_carried_selector_request(
    requests, input_view.select({1, 2}), carried, stream, mr);
  append_auxiliary_request();
  REQUIRE(selector.request_idx == static_cast<std::size_t>(preceding_request));
  REQUIRE(selector.request_idx + 1 < requests.size());

  cudf::groupby::groupby groupby(input_view.select({0}), cudf::null_policy::INCLUDE);
  auto result          = groupby.aggregate(requests, stream, mr);
  auto output_columns  = result.first->release();
  auto carried_columns = sirius::op::detail::gather_carried_columns(
    input_view.select({1, 2}),
    carried,
    selector,
    result.second[selector.request_idx].results.front()->view(),
    stream,
    mr);
  for (auto& column : carried_columns) {
    output_columns.push_back(std::move(column));
  }
  auto output = std::make_unique<cudf::table>(std::move(output_columns));
  std::vector<std::vector<int64_t>> actual(3);
  copy_data_to_host(output->view(), actual);
  REQUIRE(output->num_rows() == 2);
  std::set<int64_t> keys;
  for (cudf::size_type row = 0; row < output->num_rows(); ++row) {
    CHECK(keys.insert(actual[0][row]).second);
    CHECK(actual[1][row] == 100 * actual[0][row]);
    CHECK(actual[2][row] == -actual[1][row]);
  }
}

TEST_CASE("Grouped aggregate carries columns from one row of each group",
          "[operator][merge_grouped_agg][distinct]")
{
  auto* mem_space                                       = get_shared_mem_space();
  std::vector<int> const group_idx                      = {0};
  std::vector<cudf::aggregation::Kind> const aggregates = {cudf::aggregation::Kind::SUM};
  std::vector<int> const aggregate_idx                  = {1};
  std::vector<int> const carried_source_columns         = {2, 3};
  constexpr int num_batches                             = 3;
  constexpr int rows_per_batch                          = 20;

  std::vector<std::shared_ptr<data_batch>> inputs;
  std::vector<std::shared_ptr<data_batch>> locals;
  std::vector<std::map<int64_t, int64_t>> batch_sums(num_batches);
  std::map<int64_t, int64_t> total_sums;
  for (int b = 0; b < num_batches; ++b) {
    auto const columns = make_carried_columns(rows_per_batch, b * rows_per_batch);
    for (int r = 0; r < rows_per_batch; ++r) {
      batch_sums[b][columns[0][r]] += columns[1][r];
      total_sums[columns[0][r]] += columns[1][r];
    }
    inputs.push_back(make_int64_batch(columns, *mem_space));
    auto ro_batch = inputs.back()->to_read_only();
    locals.push_back(gpu_aggregate_impl::local_grouped_aggregate(ro_batch,
                                                                 group_idx,
                                                                 aggregates,
                                                                 aggregate_idx,
                                                                 {},
                                                                 carried_source_columns,
                                                                 any_row(2),
                                                                 cudf::get_default_stream(),
                                                                 *mem_space));
  }

  SECTION("local")
  {
    for (int b = 0; b < num_batches; ++b) {
      validate_carried_output(*locals[b], batch_sums[b]);
    }
  }

  SECTION("merge")
  {
    std::vector<read_only_data_batch> ro_batches;
    for (auto& batch : locals) {
      ro_batches.push_back(batch->to_read_only());
    }
    auto output_batch = gpu_merge_impl::merge_grouped_aggregate(ro_batches,
                                                                static_cast<int>(group_idx.size()),
                                                                aggregates,
                                                                /*num_carried=*/2,
                                                                any_row(2),
                                                                cudf::get_default_stream(),
                                                                *mem_space);
    ro_batches.clear();
    validate_carried_output(*output_batch, total_sums);
  }

  SECTION("merge refuses a width that does not count the carried columns")
  {
    std::vector<read_only_data_batch> ro_batches;
    for (auto& batch : locals) {
      ro_batches.push_back(batch->to_read_only());
    }
    REQUIRE_THROWS_AS(gpu_merge_impl::merge_grouped_aggregate(ro_batches,
                                                              static_cast<int>(group_idx.size()),
                                                              aggregates,
                                                              /*num_carried=*/1,
                                                              any_row(1),
                                                              cudf::get_default_stream(),
                                                              *mem_space),
                      std::runtime_error);
  }

  SECTION("local refuses a carried column outside the batch")
  {
    auto ro_batch = inputs[0]->to_read_only();
    REQUIRE_THROWS_AS(gpu_aggregate_impl::local_grouped_aggregate(ro_batch,
                                                                  group_idx,
                                                                  aggregates,
                                                                  aggregate_idx,
                                                                  {},
                                                                  {4},
                                                                  any_row(1),
                                                                  cudf::get_default_stream(),
                                                                  *mem_space),
                      std::runtime_error);
  }
}

TEST_CASE("Grouped aggregate carries columns beside an M2 state",
          "[operator][merge_grouped_agg][distinct]")
{
  // The keys interleave, and 24 rows give each key 8, so if a key sort were reintroduced, each
  // group's sorted start index 0, 8 or 16 would hold keys 0, 2 and 1 as input rows: a sorted
  // index read as an input row would gather another group's row.
  auto* mem_space                                       = get_shared_mem_space();
  std::vector<int> const group_idx                      = {0};
  std::vector<cudf::aggregation::Kind> const aggregates = {cudf::aggregation::Kind::M2};
  std::vector<int> const aggregate_idx                  = {1};
  std::vector<int> const carried_source_columns         = {2, 3};
  constexpr int num_batches                             = 3;
  constexpr int rows_per_batch                          = 24;
  constexpr int num_groups                              = 3;

  // The aggregated column `w` is DOUBLE, as DuckDB binds stddev_samp's input.
  auto const make_input = [&](int first_row) {
    auto const stream = cudf::get_default_stream();
    auto const ints = make_int64_batch(make_carried_columns(rows_per_batch, first_row), *mem_space);
    auto const view = sirius::get_cudf_table_view(*ints);
    std::vector<std::unique_ptr<cudf::column>> columns;
    for (cudf::size_type c = 0; c < view.num_columns(); ++c) {
      columns.push_back(c == 1 ? cudf::cast(view.column(c),
                                            cudf::data_type{cudf::type_id::FLOAT64},
                                            stream,
                                            mem_space->get_default_allocator())
                               : std::make_unique<cudf::column>(
                                   view.column(c), stream, mem_space->get_default_allocator()));
    }
    return sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                   *mem_space,
                                   stream,
                                   sirius::telemetry::batch_telemetry_info{});
  };

  std::vector<std::shared_ptr<data_batch>> inputs;
  std::vector<std::shared_ptr<data_batch>> locals;
  for (int b = 0; b < num_batches; ++b) {
    inputs.push_back(make_input(b * rows_per_batch));
    auto ro_batch = inputs.back()->to_read_only();
    locals.push_back(gpu_aggregate_impl::local_grouped_aggregate(ro_batch,
                                                                 group_idx,
                                                                 aggregates,
                                                                 aggregate_idx,
                                                                 {},
                                                                 carried_source_columns,
                                                                 any_row(2),
                                                                 cudf::get_default_stream(),
                                                                 *mem_space));
  }

  // Checks `[k, state, a, b]`: one row per key and a carried pair from one row of that key.
  auto const validate = [&](data_batch& output) {
    cudf::table_view output_table_view = sirius::get_cudf_table_view(output);
    REQUIRE(output_table_view.num_columns() == 4);
    REQUIRE(output_table_view.num_rows() == num_groups);
    CHECK(output_table_view.column(1).type().id() == cudf::type_id::STRUCT);

    std::vector<std::vector<int64_t>> actual(3);
    copy_data_to_host(output_table_view.select({0, 2, 3}), actual);
    std::set<int64_t> seen_keys;
    for (int r = 0; r < num_groups; ++r) {
      auto const k = actual[0][r];
      CHECK(seen_keys.insert(k).second);
      CHECK(actual[1][r] % 10 == k);
      CHECK(actual[1][r] + actual[2][r] == 0);
    }
  };

  SECTION("local")
  {
    for (auto& local : locals) {
      validate(*local);
    }
  }

  SECTION("merge")
  {
    std::vector<read_only_data_batch> ro_batches;
    for (auto& batch : locals) {
      ro_batches.push_back(batch->to_read_only());
    }
    auto output_batch = gpu_merge_impl::merge_grouped_aggregate(ro_batches,
                                                                static_cast<int>(group_idx.size()),
                                                                aggregates,
                                                                /*num_carried=*/2,
                                                                any_row(2),
                                                                cudf::get_default_stream(),
                                                                *mem_space);
    ro_batches.clear();
    validate(*output_batch);
  }
}

TEST_CASE("Grouped aggregate with no request keeps one row per key",
          "[operator][merge_grouped_agg][distinct]")
{
  auto* mem_space                                       = get_shared_mem_space();
  std::vector<int> const group_idx                      = {0};
  std::vector<cudf::aggregation::Kind> const aggregates = {};
  constexpr int rows_per_batch                          = 20;

  SECTION("local, with a repeated carried column and a carried key")
  {
    auto input    = make_int64_batch(make_carried_columns(rows_per_batch, 0), *mem_space);
    auto ro_batch = input->to_read_only();
    auto output   = gpu_aggregate_impl::local_grouped_aggregate(ro_batch,
                                                              group_idx,
                                                              aggregates,
                                                                {},
                                                                {},
                                                                {2, 2, 0},
                                                              any_row(3),
                                                              cudf::get_default_stream(),
                                                              *mem_space);

    cudf::table_view output_table_view = sirius::get_cudf_table_view(*output);
    REQUIRE(output_table_view.num_columns() == 4);
    REQUIRE(output_table_view.num_rows() == 3);
    std::vector<std::vector<int64_t>> actual(4);
    copy_data_to_host(output_table_view, actual);
    std::set<int64_t> seen_keys;
    for (int r = 0; r < output_table_view.num_rows(); ++r) {
      CHECK(seen_keys.insert(actual[0][r]).second);
      CHECK(actual[1][r] % 10 == actual[0][r]);
      CHECK(actual[2][r] == actual[1][r]);
      CHECK(actual[3][r] == actual[0][r]);
    }
  }

  SECTION("merge")
  {
    constexpr int num_batches = 3;
    std::vector<std::shared_ptr<data_batch>> partials;
    for (int b = 0; b < num_batches; ++b) {
      auto columns = make_carried_columns(rows_per_batch, b * rows_per_batch);
      partials.push_back(make_int64_batch({columns[0], columns[2]}, *mem_space));
    }
    std::vector<read_only_data_batch> ro_batches;
    for (auto& batch : partials) {
      ro_batches.push_back(batch->to_read_only());
    }
    auto output = gpu_merge_impl::merge_grouped_aggregate(ro_batches,
                                                          static_cast<int>(group_idx.size()),
                                                          aggregates,
                                                          /*num_carried=*/1,
                                                          any_row(1),
                                                          cudf::get_default_stream(),
                                                          *mem_space);
    ro_batches.clear();

    cudf::table_view output_table_view = sirius::get_cudf_table_view(*output);
    REQUIRE(output_table_view.num_columns() == 2);
    REQUIRE(output_table_view.num_rows() == 3);
    std::vector<std::vector<int64_t>> actual(2);
    copy_data_to_host(output_table_view, actual);
    std::set<int64_t> seen_keys;
    for (int r = 0; r < output_table_view.num_rows(); ++r) {
      CHECK(seen_keys.insert(actual[0][r]).second);
      CHECK(actual[1][r] % 10 == actual[0][r]);
    }
  }
}

namespace {

/// A single-key ascending row order over carried position @p position, NULLs last.
carried_row_order ascending_order(cudf::size_type position)
{
  return {.key_positions   = {position},
          .column_order    = {cudf::order::ASCENDING},
          .null_precedence = {cudf::null_order::AFTER}};
}

/// Reads one row per key from `[k, v, ...]`: the map from each key to its carried `v`.
std::map<int64_t, int64_t> carried_value_by_key(data_batch& output)
{
  auto const view = sirius::get_cudf_table_view(output);
  std::vector<std::vector<int64_t>> actual(2);
  copy_data_to_host(view.select({0, 1}), actual);
  std::map<int64_t, int64_t> by_key;
  for (cudf::size_type r = 0; r < view.num_rows(); ++r) {
    CHECK(by_key.emplace(actual[0][r], actual[1][r]).second);
  }
  return by_key;
}

}  // namespace

TEST_CASE("Ordered selector maps each group's minimum rank back to its row",
          "[operator][merge_grouped_agg][distinct]")
{
  // Sorted by t the rows are 2, 3, 1, 0, so the minimum ranks are 0 and 1. Read as rows they would
  // name rows 0 and 1, which the unordered selector also picks; the first rows under t are 2 and 3.
  auto* space           = get_shared_mem_space();
  auto const stream     = cudf::get_default_stream();
  auto const mr         = space->get_default_allocator();
  auto input            = make_int64_batch({{0, 1, 0, 1}, {10, 11, 12, 13}, {9, 8, 1, 2}}, *space);
  auto const input_view = sirius::get_cudf_table_view(*input);

  std::vector<cudf::groupby::aggregation_request> requests;
  auto const carried = one_selector(2, ascending_order(1)).front();
  auto selector      = sirius::op::detail::append_carried_selector_request(
    requests, input_view.select({1, 2}), carried, stream, mr);
  REQUIRE(selector.permutation != nullptr);
  cudf::groupby::groupby groupby(input_view.select({0}), cudf::null_policy::INCLUDE);
  auto result = groupby.aggregate(requests, stream, mr);
  auto output = result.first->release();
  for (auto& column : sirius::op::detail::gather_carried_columns(
         input_view.select({1, 2}),
         carried,
         selector,
         result.second[selector.request_idx].results.front()->view(),
         stream,
         mr)) {
    output.push_back(std::move(column));
  }
  auto batch = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(output)),
                                       *space,
                                       stream,
                                       sirius::telemetry::batch_telemetry_info{});
  CHECK(carried_value_by_key(*batch) == std::map<int64_t, int64_t>{{0, 12}, {1, 13}});
}

TEST_CASE("Ordered grouped aggregate with no request keeps each group's first row",
          "[operator][merge_grouped_agg][distinct]")
{
  // `t` falls with the row index, so each key's first row under `t` is its last row, which
  // cudf::distinct and the unordered selector both pass over.
  auto* mem_space = get_shared_mem_space();
  std::vector<std::vector<int64_t>> columns(3);
  for (int64_t r = 0; r < 12; ++r) {
    columns[0].push_back(r % 3);
    columns[1].push_back(r);
    columns[2].push_back(100 - r);
  }
  auto input    = make_int64_batch(columns, *mem_space);
  auto ro_batch = input->to_read_only();
  auto output   = gpu_aggregate_impl::local_grouped_aggregate(ro_batch,
                                                              {0},
                                                              {},
                                                              {},
                                                              {},
                                                              {1, 2},
                                                            one_selector(2, ascending_order(1)),
                                                            cudf::get_default_stream(),
                                                            *mem_space);
  CHECK(sirius::get_cudf_table_view(*output).num_columns() == 3);
  CHECK(carried_value_by_key(*output) == std::map<int64_t, int64_t>{{0, 9}, {1, 10}, {2, 11}});
}

TEST_CASE("Ordered grouped merge keeps each group's first row across partials",
          "[operator][merge_grouped_agg][distinct]")
{
  // Partial b holds v = 10b + k and t = 100 - v, so the third partial wins ascending and the first
  // descending. The unordered selector picks the first partial's row in both directions.
  auto* mem_space       = get_shared_mem_space();
  bool const descending = GENERATE(false, true);
  CAPTURE(descending);
  bool const with_request = GENERATE(false, true);
  CAPTURE(with_request);

  std::vector<std::shared_ptr<data_batch>> partials;
  for (int64_t b = 0; b < 3; ++b) {
    std::vector<std::vector<int64_t>> columns(with_request ? 4 : 3);
    for (int64_t k = 0; k < 3; ++k) {
      auto const v = 10 * b + k;
      columns[0].push_back(k);
      if (with_request) { columns[1].push_back(1); }
      columns[columns.size() - 2].push_back(v);
      columns.back().push_back(100 - v);
    }
    partials.push_back(make_int64_batch(columns, *mem_space));
  }
  std::vector<read_only_data_batch> ro_batches;
  for (auto& batch : partials) {
    ro_batches.push_back(batch->to_read_only());
  }
  auto order = ascending_order(1);
  if (descending) {
    std::tie(order.column_order[0], order.null_precedence[0]) = to_cudf_sort_order(
      {sirius::ast::sort_direction::descending, sirius::ast::null_placement::last});
  }
  auto const aggregates = with_request
                            ? std::vector<cudf::aggregation::Kind>{cudf::aggregation::Kind::SUM}
                            : std::vector<cudf::aggregation::Kind>{};
  auto output           = gpu_merge_impl::merge_grouped_aggregate(ro_batches,
                                                        1,
                                                        aggregates,
                                                        /*num_carried=*/2,
                                                        one_selector(2, order),
                                                        cudf::get_default_stream(),
                                                        *mem_space);
  ro_batches.clear();

  auto const view = sirius::get_cudf_table_view(*output);
  std::vector<std::vector<int64_t>> actual(2);
  copy_data_to_host(view.select({0, view.num_columns() - 2}), actual);
  std::map<int64_t, int64_t> by_key;
  for (cudf::size_type r = 0; r < view.num_rows(); ++r) {
    by_key.emplace(actual[0][r], actual[1][r]);
  }
  auto const winner = descending ? 0 : 20;
  CHECK(by_key == std::map<int64_t, int64_t>{{0, winner}, {1, winner + 1}, {2, winner + 2}});
}

TEST_CASE("Ordered grouped aggregate honors NULL placement, direction and every sort path",
          "[operator][merge_grouped_agg][distinct]")
{
  auto* mem_space   = get_shared_mem_space();
  auto const stream = cudf::get_default_stream();
  auto const mr     = mem_space->get_default_allocator();
  using sirius::ast::null_placement;
  using sirius::ast::sort_direction;

  SECTION("two keys, NULLs first under DESC")
  {
    // ORDER BY t1 DESC NULLS FIRST, t2: key 0 keeps the NULL t1 row with the lower t2 (v = 2),
    // key 1 the higher t1 tie with the lower t2 (v = 5). NULLs placed last would keep v = 3.
    std::vector<std::unique_ptr<cudf::column>> columns;
    for (auto const& values : std::vector<std::vector<int64_t>>{{0, 0, 0, 0, 1, 1, 1},
                                                                {0, 1, 2, 3, 4, 5, 6},
                                                                {5, 0, 0, 9, 4, 4, 2},
                                                                {1, 7, 3, 0, 2, 1, 0}}) {
      columns.push_back(
        sirius::test::vector_to_cudf_column<sirius::test::operator_utils::gpu_type_traits<int64_t>>(
          values, stream, mr));
    }
    columns[2] = sirius::test::operator_utils::with_nulls(
      std::move(columns[2]), {true, false, false, true, true, true, true}, stream, mr);
    auto input = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                         *mem_space,
                                         stream,
                                         sirius::telemetry::batch_telemetry_info{});
    auto const [t1_order, t1_nulls] =
      to_cudf_sort_order({sort_direction::descending, null_placement::first});
    auto const [t2_order, t2_nulls] =
      to_cudf_sort_order({sort_direction::ascending, null_placement::last});
    carried_row_order const order{.key_positions   = {1, 2},
                                  .column_order    = {t1_order, t2_order},
                                  .null_precedence = {t1_nulls, t2_nulls}};
    auto ro_batch = input->to_read_only();
    auto output   = gpu_aggregate_impl::local_grouped_aggregate(
      ro_batch, {0}, {}, {}, {}, {1, 2, 3}, one_selector(3, order), stream, *mem_space);
    CHECK(carried_value_by_key(*output) == std::map<int64_t, int64_t>{{0, 2}, {1, 5}});
  }

  SECTION("one DOUBLE key without NULLs")
  {
    // No NULL and one fixed-width key send cudf::sorted_order down its radix path. NaN sorts after
    // +inf, as in DuckDB.
    auto const nan  = std::numeric_limits<double>::quiet_NaN();
    auto const inf  = std::numeric_limits<double>::infinity();
    bool const desc = GENERATE(false, true);
    CAPTURE(desc);
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(
      sirius::test::vector_to_cudf_column<sirius::test::operator_utils::gpu_type_traits<int64_t>>(
        {0, 0, 0, 0, 0, 1, 1, 1}, stream, mr));
    columns.push_back(
      sirius::test::vector_to_cudf_column<sirius::test::operator_utils::gpu_type_traits<int64_t>>(
        {0, 1, 2, 3, 4, 5, 6, 7}, stream, mr));
    columns.push_back(
      sirius::test::vector_to_cudf_column<sirius::test::operator_utils::gpu_type_traits<double>>(
        {1.5, nan, -inf, inf, 0.0, -1.0, nan, 2.0}, stream, mr));
    auto input = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                         *mem_space,
                                         stream,
                                         sirius::telemetry::batch_telemetry_info{});
    auto const [d_order, d_nulls] = to_cudf_sort_order(
      {desc ? sort_direction::descending : sort_direction::ascending, null_placement::last});
    carried_row_order const order{
      .key_positions = {1}, .column_order = {d_order}, .null_precedence = {d_nulls}};
    auto ro_batch = input->to_read_only();
    auto output   = gpu_aggregate_impl::local_grouped_aggregate(
      ro_batch, {0}, {}, {}, {}, {1, 2}, one_selector(2, order), stream, *mem_space);
    auto const expected = desc ? std::map<int64_t, int64_t>{{0, 1}, {1, 6}}
                               : std::map<int64_t, int64_t>{{0, 2}, {1, 5}};
    CHECK(carried_value_by_key(*output) == expected);
  }
}

TEST_CASE("Ordered grouped aggregate refuses an order position outside the carried columns",
          "[operator][merge_grouped_agg][distinct]")
{
  auto* mem_space = get_shared_mem_space();
  auto input      = make_int64_batch(make_carried_columns(6, 0), *mem_space);
  auto ro_batch   = input->to_read_only();
  REQUIRE_THROWS_AS(gpu_aggregate_impl::local_grouped_aggregate(ro_batch,
                                                                {0},
                                                                {},
                                                                {},
                                                                {},
                                                                {2, 3},
                                                                one_selector(2, ascending_order(2)),
                                                                cudf::get_default_stream(),
                                                                *mem_space),
                    std::runtime_error);
}

TEST_CASE("Ordered grouped merge refuses an order position outside the carried columns",
          "[operator][merge_grouped_agg][distinct]")
{
  // Partials `[k, a, b]` with two carried columns; position 2 is past them.
  auto* mem_space = get_shared_mem_space();
  std::vector<std::shared_ptr<data_batch>> partials;
  for (int b = 0; b < 2; ++b) {
    auto const columns = make_carried_columns(6, 6 * b);
    partials.push_back(make_int64_batch({columns[0], columns[2], columns[3]}, *mem_space));
  }
  std::vector<read_only_data_batch> ro_batches;
  for (auto& batch : partials) {
    ro_batches.push_back(batch->to_read_only());
  }
  REQUIRE_THROWS_AS(gpu_merge_impl::merge_grouped_aggregate(ro_batches,
                                                            1,
                                                            {},
                                                            /*num_carried=*/2,
                                                            one_selector(2, ascending_order(2)),
                                                            cudf::get_default_stream(),
                                                            *mem_space),
                    std::runtime_error);
}

namespace {

/// A nullable column for a row-selector batch: INT64, DOUBLE or BOOL8 values, NULL where unset.
struct selector_column {
  std::variant<std::vector<int64_t>, std::vector<double>, std::vector<bool>> values;
  std::vector<bool> valid;  ///< Empty: every row valid
};

std::shared_ptr<data_batch> make_selector_batch(std::vector<selector_column> const& columns,
                                                memory_space& mem_space)
{
  using sirius::test::vector_to_cudf_column;
  using sirius::test::operator_utils::gpu_type_traits;
  auto const stream = cudf::get_default_stream();
  auto const mr     = mem_space.get_default_allocator();
  std::vector<std::unique_ptr<cudf::column>> device_columns;
  for (auto const& column : columns) {
    auto device = std::visit(
      [&](auto const& values) {
        using value_type = typename std::decay_t<decltype(values)>::value_type;
        return vector_to_cudf_column<gpu_type_traits<value_type>>(values, stream, mr);
      },
      column.values);
    if (!column.valid.empty()) {
      device =
        sirius::test::operator_utils::with_nulls(std::move(device), column.valid, stream, mr);
    }
    device_columns.push_back(std::move(device));
  }
  return sirius::make_data_batch(std::make_unique<cudf::table>(std::move(device_columns)),
                                 mem_space,
                                 stream,
                                 sirius::telemetry::batch_telemetry_info{});
}

/// Reads INT64 key column 0 and INT64 column @p value_column: each key's value, nullopt for NULL.
std::map<int64_t, std::optional<int64_t>> nullable_value_by_key(data_batch& output,
                                                                cudf::size_type value_column)
{
  auto const view = sirius::get_cudf_table_view(output);
  std::vector<std::vector<int64_t>> actual(2);
  copy_data_to_host(view.select({0, value_column}), actual);
  auto const valid = sirius::test::operator_utils::copy_validity_to_host(view.column(value_column));
  std::map<int64_t, std::optional<int64_t>> by_key;
  for (std::size_t r = 0; r < valid.size(); ++r) {
    CHECK(
      by_key.emplace(actual[0][r], valid[r] ? std::optional{actual[1][r]} : std::nullopt).second);
  }
  return by_key;
}

}  // namespace

TEST_CASE("Eligible selector skips ineligible rows and nulls a group with none",
          "[operator][merge_grouped_agg][row_selector]")
{
  // Key 0's first row under t (t = 1) is ineligible, so it keeps v = 10 (t = 2). Key 1 holds one
  // FALSE and one NULL eligibility, so its carried columns are NULL. The keys are out of order, so
  // the batch takes the hash path, with or without an M2 request beside the selector.
  auto* mem_space    = get_shared_mem_space();
  bool const with_m2 = GENERATE(false, true);
  CAPTURE(with_m2);
  std::vector<selector_column> columns{
    {std::vector<int64_t>{1, 0, 1, 0}},
    {std::vector<int64_t>{12, 10, 13, 11}},
    {std::vector<int64_t>{4, 2, 3, 1}},
    {std::vector<bool>{false, true, false, false}, {true, true, false, true}}};
  if (with_m2) { columns.push_back({std::vector<double>{1.0, 2.0, 3.0, 4.0}}); }
  auto input        = make_selector_batch(columns, *mem_space);
  auto ro_batch     = input->to_read_only();
  auto const kinds  = with_m2 ? std::vector<cudf::aggregation::Kind>{cudf::aggregation::Kind::M2}
                              : std::vector<cudf::aggregation::Kind>{};
  auto const inputs = with_m2 ? std::vector<int>{4} : std::vector<int>{};
  auto output       = gpu_aggregate_impl::local_grouped_aggregate(ro_batch,
                                                                  {0},
                                                            kinds,
                                                            inputs,
                                                                  {},
                                                                  {1, 2, 3},
                                                            one_selector(3, ascending_order(1), 2),
                                                            cudf::get_default_stream(),
                                                            *mem_space);
  auto const value  = static_cast<cudf::size_type>(with_m2 ? 2 : 1);
  CHECK(nullable_value_by_key(*output, value) ==
        std::map<int64_t, std::optional<int64_t>>{{0, 10}, {1, std::nullopt}});
  // The eligibility column comes back TRUE for a winner and NULL for a group without one.
  auto const eligibility = sirius::get_cudf_table_view(*output).column(value + 2);
  CHECK(eligibility.type().id() == cudf::type_id::BOOL8);
  CHECK(eligibility.null_count() == 1);
}

TEST_CASE("Selectors that rank the rows alike share one sort and keep their own eligibility",
          "[operator][merge_grouped_agg][row_selector]")
{
  // Columns [k, v, t, p, w, q, t2]. Under t key 0's rows run 1, 0, and under t2 0, 1. Selector 0
  // keeps v where p holds: 10 and 13. Selector 1 keeps w where q holds, so key 0 picks by its own
  // key and key 1 has no eligible row: 21 under t, 20 under t2. Ranking t2's selector by t
  // gives 21.
  auto* mem_space   = get_shared_mem_space();
  auto const stream = cudf::get_default_stream();
  auto const mr     = mem_space->get_default_allocator();
  auto input        = make_selector_batch({{std::vector<int64_t>{0, 0, 1, 1}},
                                           {std::vector<int64_t>{10, 11, 12, 13}},
                                           {std::vector<int64_t>{3, 1, 4, 2}},
                                           {std::vector<bool>{true, false, true, true}},
                                           {std::vector<int64_t>{20, 21, 22, 23}},
                                           {std::vector<bool>{true, true, false, false}},
                                           {std::vector<int64_t>{1, 3, 2, 4}}},
                                   *mem_space);
  std::vector<carried_selector> const selectors{
    {.positions = {0, 1, 2}, .order = ascending_order(1), .eligibility_position = 2},
    {.positions = {3, 4, 5}, .order = ascending_order(4), .eligibility_position = 5}};

  // Selector 1's key is input column 2 again, as at the local stage, or the copy t2, as at the
  // merge, where each selector's keys are its own gathered columns.
  bool const same_column = GENERATE(true, false);
  CAPTURE(same_column);
  std::vector<int> const sources{1, 2, 3, 4, same_column ? 2 : 6, 5};

  auto const input_view = sirius::get_cudf_table_view(*input);
  std::vector<cudf::groupby::aggregation_request> requests;
  auto const selector_requests = sirius::op::detail::append_carried_selector_requests(
    requests,
    input_view.select(std::vector<cudf::size_type>(sources.begin(), sources.end())),
    selectors,
    stream,
    mr);
  REQUIRE(selector_requests.size() == 2);
  CHECK((selector_requests[0].permutation == selector_requests[1].permutation) == same_column);
  CHECK(selector_requests[0].values.null_count() == 1);
  CHECK(selector_requests[1].values.null_count() == 2);

  auto ro_batch = input->to_read_only();
  auto output   = gpu_aggregate_impl::local_grouped_aggregate(
    ro_batch, {0}, {}, {}, {}, sources, selectors, stream, *mem_space);
  CHECK(nullable_value_by_key(*output, 1) ==
        std::map<int64_t, std::optional<int64_t>>{{0, 10}, {1, 13}});
  CHECK(nullable_value_by_key(*output, 4) ==
        std::map<int64_t, std::optional<int64_t>>{{0, same_column ? 21 : 20}, {1, std::nullopt}});
}

TEST_CASE("Eligible selector tells FALSE and NULL eligibility apart from NULL and NaN keys",
          "[operator][merge_grouped_agg][row_selector]")
{
  // One group: NaN (eligible), 1.0 (NULL eligibility), NULL (eligible), 5.0 (FALSE), 7.0
  // (eligible). NaN sorts after every number, so NULLS LAST keeps v = 5 and NULLS FIRST keeps v
  // = 3. Under NULLS LAST, NaN placed first would keep v = 1, a NULL eligibility taken as true v =
  // 2, and a FALSE one v = 4.
  auto* mem_space        = get_shared_mem_space();
  bool const nulls_first = GENERATE(false, true);
  CAPTURE(nulls_first);
  auto const nan = std::numeric_limits<double>::quiet_NaN();
  auto input     = make_selector_batch(
    {{std::vector<int64_t>{0, 0, 0, 0, 0}},
         {std::vector<int64_t>{1, 2, 3, 4, 5}},
         {std::vector<double>{nan, 1.0, 0.0, 5.0, 7.0}, {true, true, false, true, true}},
         {std::vector<bool>{true, true, true, false, true}, {true, false, true, true, true}}},
    *mem_space);
  auto const [order, nulls] = to_cudf_sort_order(
    {sirius::ast::sort_direction::ascending,
     nulls_first ? sirius::ast::null_placement::first : sirius::ast::null_placement::last});
  carried_row_order const key{
    .key_positions = {1}, .column_order = {order}, .null_precedence = {nulls}};
  auto ro_batch = input->to_read_only();
  auto output   = gpu_aggregate_impl::local_grouped_aggregate(ro_batch,
                                                              {0},
                                                              {},
                                                              {},
                                                              {},
                                                              {1, 2, 3},
                                                            one_selector(3, key, 2),
                                                            cudf::get_default_stream(),
                                                            *mem_space);
  CHECK(nullable_value_by_key(*output, 1) ==
        std::map<int64_t, std::optional<int64_t>>{{0, nulls_first ? 3 : 5}});
}

TEST_CASE("Eligible selector with no request does not take the any-row shortcut",
          "[operator][merge_grouped_agg][row_selector]")
{
  // cudf::distinct would keep an arbitrary row of key 0 and a row of key 1, which has none
  // eligible.
  auto* mem_space = get_shared_mem_space();
  auto input      = make_selector_batch({{std::vector<int64_t>{0, 0, 1}},
                                         {std::vector<int64_t>{1, 2, 3}},
                                         {std::vector<bool>{false, true, false}}},
                                   *mem_space);
  auto ro_batch   = input->to_read_only();
  auto output     = gpu_aggregate_impl::local_grouped_aggregate(ro_batch,
                                                                {0},
                                                                {},
                                                                {},
                                                                {},
                                                                {1, 2},
                                                            one_selector(2, {}, 1),
                                                            cudf::get_default_stream(),
                                                            *mem_space);
  CHECK(nullable_value_by_key(*output, 1) ==
        std::map<int64_t, std::optional<int64_t>>{{0, 2}, {1, std::nullopt}});
}

TEST_CASE("Eligible merge ranks only partial rows whose eligibility is TRUE",
          "[operator][merge_grouped_agg][row_selector]")
{
  // Partials `[k, v, t, e]`. Key 0 has an eligible winner in both, and the second ranks first. Key
  // 1's only eligible row is in the second partial; the first partial's row is a NULL-gathered
  // local group whose NULL key would rank first under NULLS FIRST. Key 2 has no eligible row.
  auto* mem_space = get_shared_mem_space();
  auto first      = make_selector_batch({{std::vector<int64_t>{0, 1, 2}},
                                         {std::vector<int64_t>{10, 0, 0}, {true, false, false}},
                                         {std::vector<int64_t>{5, 0, 0}, {true, false, false}},
                                         {std::vector<bool>{true, true, true}, {true, false, false}}},
                                   *mem_space);
  auto second     = make_selector_batch({{std::vector<int64_t>{0, 1, 2}},
                                         {std::vector<int64_t>{20, 30, 0}, {true, true, false}},
                                         {std::vector<int64_t>{3, 9, 0}, {true, true, false}},
                                         {std::vector<bool>{true, true, true}, {true, true, false}}},
                                    *mem_space);
  std::vector<read_only_data_batch> ro_batches;
  ro_batches.push_back(first->to_read_only());
  ro_batches.push_back(second->to_read_only());
  auto const [order, nulls] = to_cudf_sort_order(
    {sirius::ast::sort_direction::ascending, sirius::ast::null_placement::first});
  carried_row_order const key{
    .key_positions = {1}, .column_order = {order}, .null_precedence = {nulls}};
  auto output = gpu_merge_impl::merge_grouped_aggregate(ro_batches,
                                                        1,
                                                        {},
                                                        /*num_carried=*/3,
                                                        one_selector(3, key, 2),
                                                        cudf::get_default_stream(),
                                                        *mem_space);
  ro_batches.clear();
  CHECK(nullable_value_by_key(*output, 1) ==
        std::map<int64_t, std::optional<int64_t>>{{0, 20}, {1, 30}, {2, std::nullopt}});
}

TEST_CASE("Two selectors pick their own rows through the merge",
          "[operator][merge_grouped_agg][row_selector]")
{
  // Partials `[k, a, b, t, u]`: selector 0 fills a and t and takes the smallest t, selector 1 fills
  // b and u and takes the largest u. The rows that win differ, so one shared selector returns a
  // and b from one partial. Positions interleave, so each gather must land at its own positions.
  auto* mem_space = get_shared_mem_space();
  std::vector<std::shared_ptr<data_batch>> partials;
  for (auto const& [a, t, b, u] : std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t>>{
         {1, 5, 10, 1}, {2, 3, 20, 2}, {3, 4, 30, 9}}) {
    partials.push_back(make_int64_batch({{0}, {a}, {b}, {t}, {u}}, *mem_space));
  }
  std::vector<read_only_data_batch> ro_batches;
  for (auto& batch : partials) {
    ro_batches.push_back(batch->to_read_only());
  }
  auto const [descending, descending_nulls] = to_cudf_sort_order(
    {sirius::ast::sort_direction::descending, sirius::ast::null_placement::last});
  std::vector<carried_selector> const selectors{
    {.positions = {0, 2}, .order = ascending_order(2)},
    {.positions = {1, 3},
     .order     = {
           .key_positions = {3}, .column_order = {descending}, .null_precedence = {descending_nulls}}}};
  auto output = gpu_merge_impl::merge_grouped_aggregate(ro_batches,
                                                        1,
                                                        {},
                                                        /*num_carried=*/4,
                                                        selectors,
                                                        cudf::get_default_stream(),
                                                        *mem_space);
  ro_batches.clear();
  auto const view = sirius::get_cudf_table_view(*output);
  REQUIRE(view.num_columns() == 5);
  std::vector<std::vector<int64_t>> actual(5);
  copy_data_to_host(view, actual);
  REQUIRE(view.num_rows() == 1);
  CHECK(std::vector<int64_t>{actual[1][0], actual[2][0], actual[3][0], actual[4][0]} ==
        std::vector<int64_t>{2, 30, 3, 9});
}

TEST_CASE("Merge selectors with equal orders keep their own keys and eligibility",
          "[operator][merge_grouped_agg][row_selector]")
{
  // Partials [k, v, t, e1, w, t2, e2], one key. Each selector's key is its own column, as after a
  // local stage. Selector 0 may take partials 2 and 3 and ranks 2 first by t: v = 2. Selector 1
  // may take 1 and 3 and ranks 3 first by t2: w = 30. Ranking selector 1 by t gives 10, and
  // masking it with e1 gives 20.
  auto* mem_space = get_shared_mem_space();
  using row       = std::tuple<int64_t, int64_t, bool, int64_t, int64_t, bool>;
  std::vector<std::shared_ptr<data_batch>> partials;
  for (auto const& [v, t, e1, w, t2, e2] : std::vector<row>{
         {1, 1, false, 10, 3, true}, {2, 2, true, 20, 1, false}, {3, 3, true, 30, 2, true}}) {
    partials.push_back(make_selector_batch({{std::vector<int64_t>{0}},
                                            {std::vector<int64_t>{v}},
                                            {std::vector<int64_t>{t}},
                                            {std::vector<bool>{e1}},
                                            {std::vector<int64_t>{w}},
                                            {std::vector<int64_t>{t2}},
                                            {std::vector<bool>{e2}}},
                                           *mem_space));
  }
  std::vector<read_only_data_batch> ro_batches;
  for (auto& batch : partials) {
    ro_batches.push_back(batch->to_read_only());
  }
  std::vector<carried_selector> const selectors{
    {.positions = {0, 1, 2}, .order = ascending_order(1), .eligibility_position = 2},
    {.positions = {3, 4, 5}, .order = ascending_order(4), .eligibility_position = 5}};
  auto output = gpu_merge_impl::merge_grouped_aggregate(ro_batches,
                                                        1,
                                                        {},
                                                        /*num_carried=*/6,
                                                        selectors,
                                                        cudf::get_default_stream(),
                                                        *mem_space);
  ro_batches.clear();
  CHECK(nullable_value_by_key(*output, 1) == std::map<int64_t, std::optional<int64_t>>{{0, 2}});
  CHECK(nullable_value_by_key(*output, 4) == std::map<int64_t, std::optional<int64_t>>{{0, 30}});
}

TEST_CASE("Merge selectors weigh every row of a key that repeats within one partial",
          "[operator][merge_grouped_agg][row_selector]")
{
  // Partials `[k, v, t, e, w, u]`: selector 0 fills v, t and e and takes the smallest eligible t,
  // selector 1 fills w and u and takes the largest u. Key 0's winners are different rows of the
  // first partial, so keeping either one of them alone changes a result. Key 1 has no eligible row.
  auto* mem_space = get_shared_mem_space();
  auto first      = make_selector_batch({{std::vector<int64_t>{0, 0, 1}},
                                         {std::vector<int64_t>{1, 2, 3}},
                                         {std::vector<int64_t>{1, 2, 1}},
                                         {std::vector<bool>{false, true, false}},
                                         {std::vector<int64_t>{10, 20, 30}},
                                         {std::vector<int64_t>{9, 5, 1}}},
                                   *mem_space);
  auto second     = make_selector_batch({{std::vector<int64_t>{0, 1}},
                                         {std::vector<int64_t>{4, 5}},
                                         {std::vector<int64_t>{3, 2}},
                                         {std::vector<bool>{true, false}},
                                         {std::vector<int64_t>{40, 50}},
                                         {std::vector<int64_t>{7, 2}}},
                                    *mem_space);
  std::vector<read_only_data_batch> ro_batches;
  ro_batches.push_back(first->to_read_only());
  ro_batches.push_back(second->to_read_only());
  auto const [descending, descending_nulls] = to_cudf_sort_order(
    {sirius::ast::sort_direction::descending, sirius::ast::null_placement::last});
  std::vector<carried_selector> const selectors{
    {.positions = {0, 1, 2}, .order = ascending_order(1), .eligibility_position = 2},
    {.positions = {3, 4},
     .order     = {
           .key_positions = {4}, .column_order = {descending}, .null_precedence = {descending_nulls}}}};
  auto output = gpu_merge_impl::merge_grouped_aggregate(ro_batches,
                                                        1,
                                                        {},
                                                        /*num_carried=*/5,
                                                        selectors,
                                                        cudf::get_default_stream(),
                                                        *mem_space);
  ro_batches.clear();
  CHECK(nullable_value_by_key(*output, 1) ==
        std::map<int64_t, std::optional<int64_t>>{{0, 2}, {1, std::nullopt}});
  CHECK(nullable_value_by_key(*output, 4) ==
        std::map<int64_t, std::optional<int64_t>>{{0, 10}, {1, 50}});
}

TEST_CASE("Merge selectors weigh every row of a key that repeats within a lone partial",
          "[operator][merge_grouped_agg][row_selector]")
{
  // A grouped PARTITION can hand the merge one batch that repeats a key. Same columns and
  // selectors as the case above, with only its first partial: key 0's two winners are different
  // rows of it, and key 1 has no eligible row.
  auto* mem_space = get_shared_mem_space();
  auto only       = make_selector_batch({{std::vector<int64_t>{0, 0, 1}},
                                         {std::vector<int64_t>{1, 2, 3}},
                                         {std::vector<int64_t>{1, 2, 1}},
                                         {std::vector<bool>{false, true, false}},
                                         {std::vector<int64_t>{10, 20, 30}},
                                         {std::vector<int64_t>{9, 5, 1}}},
                                  *mem_space);
  std::vector<read_only_data_batch> ro_batches;
  ro_batches.push_back(only->to_read_only());
  auto const [descending, descending_nulls] = to_cudf_sort_order(
    {sirius::ast::sort_direction::descending, sirius::ast::null_placement::last});
  std::vector<carried_selector> const selectors{
    {.positions = {0, 1, 2}, .order = ascending_order(1), .eligibility_position = 2},
    {.positions = {3, 4},
     .order     = {
           .key_positions = {4}, .column_order = {descending}, .null_precedence = {descending_nulls}}}};
  auto output = gpu_merge_impl::merge_grouped_aggregate(ro_batches,
                                                        1,
                                                        {},
                                                        /*num_carried=*/5,
                                                        selectors,
                                                        cudf::get_default_stream(),
                                                        *mem_space);
  ro_batches.clear();
  CHECK(nullable_value_by_key(*output, 1) ==
        std::map<int64_t, std::optional<int64_t>>{{0, 2}, {1, std::nullopt}});
  CHECK(nullable_value_by_key(*output, 4) ==
        std::map<int64_t, std::optional<int64_t>>{{0, 10}, {1, 30}});
}

TEST_CASE("Grouped aggregate refuses selectors that do not partition the carried columns",
          "[operator][merge_grouped_agg][row_selector]")
{
  using sirius::op::detail::require_valid_selectors;
  auto const check = [](std::vector<carried_selector> const& selectors, std::size_t num_carried) {
    REQUIRE_THROWS_AS(require_valid_selectors(selectors, num_carried, "test"), std::runtime_error);
  };
  SECTION("overlap") { check({{.positions = {0, 1}}, {.positions = {1}}}, 2); }
  SECTION("gap") { check({{.positions = {0}}}, 2); }
  SECTION("no selector for carried columns") { check({}, 1); }
  SECTION("a selector with no position") { check({{.positions = {0}}, {}}, 1); }
  SECTION("a key another selector fills")
  {
    check({{.positions = {0}, .order = ascending_order(1)}, {.positions = {1}}}, 2);
  }
  SECTION("an eligibility position another selector fills")
  {
    check({{.positions = {0}, .eligibility_position = 1}, {.positions = {1}}}, 2);
  }
  SECTION("a valid partition passes")
  {
    REQUIRE_NOTHROW(require_valid_selectors(
      std::vector<carried_selector>{{.positions = {1}},
                                    {.positions = {0, 2}, .eligibility_position = 2}},
      3,
      "test"));
  }
  SECTION("a non-BOOL8 eligibility column")
  {
    auto* mem_space = get_shared_mem_space();
    auto input      = make_int64_batch({{0, 1}, {1, 2}, {1, 0}}, *mem_space);
    auto ro_batch   = input->to_read_only();
    REQUIRE_THROWS_AS(gpu_aggregate_impl::local_grouped_aggregate(ro_batch,
                                                                  {0},
                                                                  {},
                                                                  {},
                                                                  {},
                                                                  {1, 2},
                                                                  one_selector(2, {}, 1),
                                                                  cudf::get_default_stream(),
                                                                  *mem_space),
                      std::runtime_error);
  }
}

TEST_CASE("Only a lone any-row selector lets a kernel keep an arbitrary row",
          "[operator][merge_grouped_agg][row_selector]")
{
  using sirius::op::detail::keeps_any_row;
  CHECK(keeps_any_row(any_row(2)));
  CHECK_FALSE(keeps_any_row({}));
  CHECK_FALSE(keeps_any_row(one_selector(2, ascending_order(1))));
  CHECK_FALSE(keeps_any_row(one_selector(2, {}, 1)));
  CHECK_FALSE(keeps_any_row(std::vector<carried_selector>{{.positions = {0}}, {.positions = {1}}}));
}

namespace {

batches_with_handles create_batches_with_local_orderby_result(
  const int num_batches,
  const std::vector<int>& num_base_input_rows,
  const std::vector<cudf::data_type>& column_types,
  const std::vector<int>& order_key_idx,
  const std::vector<cudf::order>& column_order,
  const std::vector<cudf::null_order>& null_precedence,
  memory_space& mem_space)
{
  // Base input batches, make order key value ranges small
  std::vector<std::optional<std::pair<int, int>>> ranges(column_types.size(), std::nullopt);
  for (int idx : order_key_idx) {
    ranges[idx] = {0, 4};
  }
  auto base_input = create_batches_with_random_data(
    num_batches, num_base_input_rows, column_types, ranges, mem_space);

  // Compute local order_by
  batches_with_handles result;
  std::vector<int> projections(column_types.size());
  for (size_t i = 0; i < column_types.size(); ++i) {
    projections[i] = i;
  }
  for (int i = 0; i < num_batches; ++i) {
    auto ro_batch = base_input.batches[i]->to_read_only();
    auto batch    = gpu_order_impl::local_order_by(ro_batch,
                                                order_key_idx,
                                                column_order,
                                                null_precedence,
                                                projections,
                                                cudf::get_default_stream(),
                                                mem_space);
    result.batches.push_back(std::move(batch));
  }
  return result;
}

void validate_order_by(const std::vector<std::shared_ptr<data_batch>>& input_batches,
                       data_batch& output,
                       const std::vector<int>& order_key_idx,
                       const std::vector<cudf::order>& column_order)
{
  std::vector<cudf::table_view> input_table_views;
  int expected_num_rows = 0;
  for (const auto& input_batch : input_batches) {
    input_table_views.push_back(sirius::get_cudf_table_view(*input_batch));
    expected_num_rows += input_table_views.back().num_rows();
  }
  cudf::table_view output_table_view = sirius::get_cudf_table_view(output);

  REQUIRE(output_table_view.num_rows() == expected_num_rows);
  REQUIRE(output_table_view.num_columns() == input_table_views[0].num_columns());
  for (int c = 0; c < output_table_view.num_columns(); ++c) {
    REQUIRE(output_table_view.column(c).type().id() == input_table_views[0].column(c).type().id());
  }

  std::vector<std::vector<int64_t>> actual(output_table_view.num_columns());
  copy_data_to_host(output_table_view, actual);
  auto comp = [&](int r) {
    for (size_t i = 0; i < order_key_idx.size(); ++i) {
      int col = order_key_idx[i];
      if (actual[col][r] == actual[col][r - 1]) { continue; }
      return (column_order[i] == cudf::order::ASCENDING && actual[col][r] > actual[col][r - 1]) ||
             (column_order[i] == cudf::order::DESCENDING && actual[col][r] < actual[col][r - 1]);
    }
    return true;
  };
  for (int r = 1; r < output_table_view.num_rows(); ++r) {
    REQUIRE(comp(r));
  }
}

}  // namespace

TEST_CASE("Merge order-by basic", "[operator][merge_order_by]")
{
  auto* mem_space                                = get_shared_mem_space();
  constexpr int num_batches                      = 10;
  constexpr size_t num_base_input_rows_per_batch = 100;
  std::vector<int> num_base_input_rows(num_batches, num_base_input_rows_per_batch);
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> order_key_idx            = {0, 1, 2};
  std::vector<cudf::order> column_order     = {
    cudf::order::ASCENDING, cudf::order::DESCENDING, cudf::order::ASCENDING};
  std::vector<cudf::null_order> null_precedence = {
    cudf::null_order::AFTER, cudf::null_order::BEFORE, cudf::null_order::AFTER};

  auto input = create_batches_with_local_orderby_result(num_batches,
                                                        num_base_input_rows,
                                                        column_types,
                                                        order_key_idx,
                                                        column_order,
                                                        null_precedence,
                                                        *mem_space);
  std::vector<read_only_data_batch> ro_batches;
  for (auto& b : input.batches) {
    ro_batches.push_back(b->to_read_only());
  }
  auto output_batch = gpu_merge_impl::merge_order_by(ro_batches,
                                                     order_key_idx,
                                                     column_order,
                                                     null_precedence,
                                                     cudf::get_default_stream(),
                                                     *mem_space);
  ro_batches.clear();
  validate_order_by(input.batches, *output_batch, order_key_idx, column_order);
}

TEST_CASE("Merge order-by with invalid input", "[operator][merge_order_by]")
{
  auto* mem_space                                = get_shared_mem_space();
  int num_batches                                = 1;
  constexpr size_t num_base_input_rows_per_batch = 100;
  std::vector<int> num_base_input_rows(num_batches, num_base_input_rows_per_batch);
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> order_key_idx            = {0, 1, 2};
  std::vector<cudf::order> column_order     = {
    cudf::order::ASCENDING, cudf::order::DESCENDING, cudf::order::ASCENDING};
  std::vector<cudf::null_order> null_precedence = {
    cudf::null_order::AFTER, cudf::null_order::BEFORE, cudf::null_order::AFTER};

  // Invalid input: less than two input batches
  auto input = create_batches_with_local_orderby_result(num_batches,
                                                        num_base_input_rows,
                                                        column_types,
                                                        order_key_idx,
                                                        column_order,
                                                        null_precedence,
                                                        *mem_space);
  {
    std::vector<read_only_data_batch> ro;
    for (auto& b : input.batches) {
      ro.push_back(b->to_read_only());
    }
    REQUIRE_THROWS_AS(
      gpu_merge_impl::merge_order_by(
        ro, order_key_idx, column_order, null_precedence, cudf::get_default_stream(), *mem_space),
      std::runtime_error);
  }

  // Invalid input: mismatch between sizes of `order_key_idx`, `column_order`, and `null_precedence`
  num_batches         = 10;
  num_base_input_rows = std::vector<int>(num_batches, num_base_input_rows_per_batch);
  auto input2         = create_batches_with_local_orderby_result(num_batches,
                                                         num_base_input_rows,
                                                         column_types,
                                                         order_key_idx,
                                                         column_order,
                                                         null_precedence,
                                                         *mem_space);
  order_key_idx.push_back(3);
  {
    std::vector<read_only_data_batch> ro;
    for (auto& b : input2.batches) {
      ro.push_back(b->to_read_only());
    }
    REQUIRE_THROWS_AS(
      gpu_merge_impl::merge_order_by(
        ro, order_key_idx, column_order, null_precedence, cudf::get_default_stream(), *mem_space),
      std::runtime_error);
  }
}

TEST_CASE("Merge order-by with empty local order-by results", "[operator][merge_order_by]")
{
  auto* mem_space                                = get_shared_mem_space();
  constexpr int num_batches                      = 10;
  constexpr size_t num_base_input_rows_per_batch = 0;
  std::vector<int> num_base_input_rows(num_batches, num_base_input_rows_per_batch);
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> order_key_idx            = {0, 1, 2};
  std::vector<cudf::order> column_order     = {
    cudf::order::ASCENDING, cudf::order::DESCENDING, cudf::order::ASCENDING};
  std::vector<cudf::null_order> null_precedence = {
    cudf::null_order::AFTER, cudf::null_order::BEFORE, cudf::null_order::AFTER};

  auto input = create_batches_with_local_orderby_result(num_batches,
                                                        num_base_input_rows,
                                                        column_types,
                                                        order_key_idx,
                                                        column_order,
                                                        null_precedence,
                                                        *mem_space);
  std::vector<read_only_data_batch> ro_batches;
  for (auto& b : input.batches) {
    ro_batches.push_back(b->to_read_only());
  }
  auto output_batch = gpu_merge_impl::merge_order_by(ro_batches,
                                                     order_key_idx,
                                                     column_order,
                                                     null_precedence,
                                                     cudf::get_default_stream(),
                                                     *mem_space);
  ro_batches.clear();
  validate_order_by(input.batches, *output_batch, order_key_idx, column_order);
}

TEST_CASE("Merge order-by with mixed empty and non-empty local order-by results",
          "[operator][merge_order_by]")
{
  auto* mem_space           = get_shared_mem_space();
  constexpr int num_batches = 10;
  std::vector<int> num_base_input_rows;
  for (int i = 0; i < num_batches; ++i) {
    num_base_input_rows.push_back(i % 2 == 1 ? 0 : (i + 1) * 10);
  }
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> order_key_idx            = {0, 1, 2};
  std::vector<cudf::order> column_order     = {
    cudf::order::ASCENDING, cudf::order::DESCENDING, cudf::order::ASCENDING};
  std::vector<cudf::null_order> null_precedence = {
    cudf::null_order::AFTER, cudf::null_order::BEFORE, cudf::null_order::AFTER};

  auto input = create_batches_with_local_orderby_result(num_batches,
                                                        num_base_input_rows,
                                                        column_types,
                                                        order_key_idx,
                                                        column_order,
                                                        null_precedence,
                                                        *mem_space);
  std::vector<read_only_data_batch> ro_batches;
  for (auto& b : input.batches) {
    ro_batches.push_back(b->to_read_only());
  }
  auto output_batch = gpu_merge_impl::merge_order_by(ro_batches,
                                                     order_key_idx,
                                                     column_order,
                                                     null_precedence,
                                                     cudf::get_default_stream(),
                                                     *mem_space);
  ro_batches.clear();
  validate_order_by(input.batches, *output_batch, order_key_idx, column_order);
}

namespace {

using sirius::test::vector_to_cudf_column;
using sirius::test::operator_utils::gpu_type_traits;

template <typename Key = int64_t>
std::shared_ptr<data_batch> make_partial(std::vector<Key> const& keys,
                                         std::vector<int64_t> const& sums,
                                         memory_space& mem_space)
{
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(vector_to_cudf_column<gpu_type_traits<Key>>(keys));
  columns.push_back(vector_to_cudf_column<gpu_type_traits<int64_t>>(sums));
  return sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                 mem_space,
                                 cudf::get_default_stream(),
                                 sirius::telemetry::batch_telemetry_info{});
}

}  // namespace

TEST_CASE("Grouped merge aggregate of sorted partials that arrive out of order",
          "[operator][merge_grouped_agg]")
{
  // Partials of a table pinned in key order: each is sorted, they cover consecutive key ranges,
  // and neighbours may share a boundary key. They arrive out of order, so only ordering them by
  // their first key makes the concatenation sorted.
  auto* mem_space                                  = get_shared_mem_space();
  std::vector<std::shared_ptr<data_batch>> batches = {
    make_partial({10, 11, 12}, {1, 2, 3}, *mem_space),
    make_partial({0, 1, 2}, {4, 5, 6}, *mem_space),
    make_partial({12, 13}, {7, 8}, *mem_space)};
  std::vector<cudf::aggregation::Kind> aggregates = {cudf::aggregation::Kind::SUM};

  std::vector<read_only_data_batch> ro_batches;
  for (auto& batch : batches) {
    ro_batches.push_back(batch->to_read_only());
  }
  auto output_batch = gpu_merge_impl::merge_grouped_aggregate(
    ro_batches, 1, aggregates, 0, {}, cudf::get_default_stream(), *mem_space);
  ro_batches.clear();
  validate_grouped_aggregate(batches, *output_batch, 1, aggregates);
  REQUIRE(sirius::get_cudf_table_view(*output_batch).num_rows() == 7);
}

TEST_CASE("Grouped merge aggregate of sorted partials with INT32 keys, ties and out of order",
          "[operator][merge_grouped_agg]")
{
  // The first keys are ordered on the device for any integer-like key; partials with equal first
  // keys keep their input order.
  auto* mem_space                                  = get_shared_mem_space();
  std::vector<std::shared_ptr<data_batch>> batches = {
    make_partial<int32_t>({7, 8, 9}, {1, 2, 3}, *mem_space),
    make_partial<int32_t>({-3, 0, 7}, {4, 5, 6}, *mem_space),
    make_partial<int32_t>({7, 7, 10}, {7, 8, 9}, *mem_space)};
  std::vector<cudf::aggregation::Kind> aggregates = {cudf::aggregation::Kind::SUM};

  std::vector<read_only_data_batch> ro_batches;
  for (auto& batch : batches) {
    ro_batches.push_back(batch->to_read_only());
  }
  auto output_batch = gpu_merge_impl::merge_grouped_aggregate(
    ro_batches, 1, aggregates, 0, {}, cudf::get_default_stream(), *mem_space);
  ro_batches.clear();
  validate_grouped_aggregate(batches, *output_batch, 1, aggregates);
  REQUIRE(sirius::get_cudf_table_view(*output_batch).num_rows() == 6);
}

TEST_CASE("Grouped merge aggregate of partials that are not sorted",
          "[operator][merge_grouped_agg]")
{
  // Overlapping, unsorted partials fail the sortedness check, so the hash group-by runs.
  auto* mem_space                                  = get_shared_mem_space();
  std::vector<std::shared_ptr<data_batch>> batches = {
    make_partial({5, 1, 9, 1}, {1, 2, 3, 4}, *mem_space),
    make_partial({9, 5, 0}, {5, 6, 7}, *mem_space)};
  std::vector<cudf::aggregation::Kind> aggregates = {cudf::aggregation::Kind::SUM};

  std::vector<read_only_data_batch> ro_batches;
  for (auto& batch : batches) {
    ro_batches.push_back(batch->to_read_only());
  }
  auto output_batch = gpu_merge_impl::merge_grouped_aggregate(
    ro_batches, 1, aggregates, 0, {}, cudf::get_default_stream(), *mem_space);
  ro_batches.clear();
  validate_grouped_aggregate(batches, *output_batch, 1, aggregates);
  REQUIRE(sirius::get_cudf_table_view(*output_batch).num_rows() == 4);
}
