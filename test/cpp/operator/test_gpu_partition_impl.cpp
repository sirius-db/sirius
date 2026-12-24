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

#include "catch.hpp"
#include "data/data_batch_utils.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "op/partition/gpu_partition_impl.hpp"
#include "operator_test_utils.hpp"
#include "scan/test_utils.hpp"
#include "utils/utils.hpp"

#include <cudf/null_mask.hpp>
#include <cudf/utilities/bit.hpp>

#include <rmm/cuda_stream.hpp>

#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <string>

using namespace sirius;
using namespace cucascade;
using namespace cucascade::memory;
using namespace sirius::op;

namespace {

sirius::memory::sirius_memory_reservation_manager& get_shared_manager()
{
  static auto manager = initialize_memory_manager();
  return *manager;
}

memory_space* get_shared_mem_space() { return get_shared_manager().get_memory_space(Tier::GPU, 0); }

/**
 * @brief Create a batch with random data in idle state.
 *
 * @return A shared_ptr to the newly created data_batch (idle state, ready for reading).
 */
std::shared_ptr<data_batch> create_batch_with_random_data(
  const int num_rows,
  const std::vector<cudf::data_type>& column_types,
  std::vector<std::optional<std::pair<int, int>>>& ranges,
  memory_space& mem_space)
{
  // Base input batches, make value ranges small so that we have duplicated partition keys
  for (size_t i = 0; i < ranges.size(); ++i) {
    if (!ranges[i].has_value()) { ranges[i] = {0, 4}; }
  }
  auto table = create_cudf_table_with_random_data(
    num_rows, column_types, ranges, cudf::get_default_stream(), mem_space.get_default_allocator());
  return sirius::make_data_batch(std::move(table),
                                 mem_space,
                                 cudf::get_default_stream(),
                                 sirius::telemetry::batch_telemetry_info{});
}

void copy_data_to_host_by_rows(cudf::table_view table, std::vector<std::vector<int64_t>>& h_rows)
{
  std::vector<std::vector<int64_t>> h_cols(table.num_columns());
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
          h_cols[c].push_back(val);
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
          h_cols[c].push_back(val);
        }
        break;
      }
      default:
        throw std::runtime_error("Unsupported cudf::data_type in `pull_data_to_host()`: " +
                                 std::to_string(static_cast<int>(col.type().id())));
    }
  }
  for (int r = 0; r < table.num_rows(); ++r) {
    h_rows.emplace_back(table.num_columns());
    auto& row = h_rows.back();
    for (int c = 0; c < table.num_columns(); ++c) {
      row[c] = h_cols[c][r];
    }
  }
}

void validate_hash_partition(data_batch& input_batch,
                             const std::vector<std::shared_ptr<data_batch>>& output_batches,
                             int num_partitions)
{
  cudf::table_view input_table_view = sirius::get_cudf_table_view(input_batch);
  std::vector<cudf::table_view> output_table_views;
  for (const auto& output_batch : output_batches) {
    output_table_views.push_back(sirius::get_cudf_table_view(*output_batch));
  }

  // Check metadata
  REQUIRE(output_batches.size() == static_cast<size_t>(num_partitions));
  int actual_num_rows = 0;
  for (const auto& output_table : output_table_views) {
    actual_num_rows += output_table.num_rows();
    REQUIRE(output_table.num_columns() == input_table_view.num_columns());
    for (int c = 0; c < output_table.num_columns(); ++c) {
      REQUIRE(output_table.column(c).type().id() == input_table_view.column(c).type().id());
    }
  }
  REQUIRE(actual_num_rows == input_table_view.num_rows());

  // Check data
  std::vector<std::vector<int64_t>> h_input_rows;
  copy_data_to_host_by_rows(input_table_view, h_input_rows);
  std::vector<std::vector<std::vector<int64_t>>> h_output_rows(num_partitions);
  for (int i = 0; i < num_partitions; ++i) {
    copy_data_to_host_by_rows(output_table_views[i], h_output_rows[i]);
  }

  std::multiset<std::vector<int64_t>> output_set;
  for (const auto& partition : h_output_rows) {
    for (const auto& row : partition) {
      REQUIRE(!output_set.contains(row));
    }
    output_set.insert(partition.begin(), partition.end());
  }
  std::multiset<std::vector<int64_t>> input_set(h_input_rows.begin(), h_input_rows.end());
  REQUIRE(input_set == output_set);
}

}  // namespace

TEST_CASE("Hash partition basic", "[operator][hash_partition]")
{
  auto* mem_space                           = get_shared_mem_space();
  constexpr size_t num_input_rows           = 100;
  constexpr size_t num_partitions           = 4;
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> partition_key_idx        = {0, 1};
  std::vector<std::optional<std::pair<int, int>>> ranges(column_types.size(), std::nullopt);

  auto input_batch =
    create_batch_with_random_data(num_input_rows, column_types, ranges, *mem_space);
  std::vector<std::shared_ptr<data_batch>> output_batches;
  {
    auto ro        = input_batch->to_read_only();
    output_batches = gpu_partition_impl::hash_partition(
      ro, partition_key_idx, num_partitions, cudf::get_default_stream(), *mem_space);
  }
  validate_hash_partition(*input_batch, output_batches, num_partitions);
}

TEST_CASE("Hash partition with invalid input", "[operator][hash_partition]")
{
  auto* mem_space                           = get_shared_mem_space();
  constexpr size_t num_input_rows           = 100;
  constexpr size_t num_partitions           = 1;
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> partition_key_idx        = {0, 1};
  std::vector<std::optional<std::pair<int, int>>> ranges(column_types.size(), std::nullopt);

  auto input_batch =
    create_batch_with_random_data(num_input_rows, column_types, ranges, *mem_space);
  {
    auto ro = input_batch->to_read_only();
    REQUIRE_THROWS_AS(
      gpu_partition_impl::hash_partition(
        ro, partition_key_idx, num_partitions, cudf::get_default_stream(), *mem_space),
      std::runtime_error);
  }
}

TEST_CASE("Hash partition with empty input", "[operator][hash_partition]")
{
  auto* mem_space                           = get_shared_mem_space();
  constexpr size_t num_input_rows           = 0;
  constexpr size_t num_partitions           = 4;
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> partition_key_idx        = {0, 1};
  std::vector<std::optional<std::pair<int, int>>> ranges(column_types.size(), std::nullopt);

  auto input_batch =
    create_batch_with_random_data(num_input_rows, column_types, ranges, *mem_space);
  std::vector<std::shared_ptr<data_batch>> output_batches;
  {
    auto ro        = input_batch->to_read_only();
    output_batches = gpu_partition_impl::hash_partition(
      ro, partition_key_idx, num_partitions, cudf::get_default_stream(), *mem_space);
  }
  validate_hash_partition(*input_batch, output_batches, num_partitions);
}

TEST_CASE("Hash partition with all the same partitioning keys", "[operator][hash_partition]")
{
  auto* mem_space                                        = get_shared_mem_space();
  constexpr size_t num_input_rows                        = 100;
  constexpr size_t num_partitions                        = 4;
  std::vector<cudf::data_type> column_types              = {cudf::data_type{cudf::type_id::INT32},
                                                            cudf::data_type{cudf::type_id::INT64},
                                                            cudf::data_type{cudf::type_id::INT32},
                                                            cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> partition_key_idx                     = {0, 1};
  std::vector<std::optional<std::pair<int, int>>> ranges = {
    std::optional<std::pair<int, int>>({0, 0}),
    std::optional<std::pair<int, int>>({1, 1}),
    std::nullopt,
    std::nullopt};

  auto input_batch =
    create_batch_with_random_data(num_input_rows, column_types, ranges, *mem_space);
  std::vector<std::shared_ptr<data_batch>> output_batches;
  {
    auto ro        = input_batch->to_read_only();
    output_batches = gpu_partition_impl::hash_partition(
      ro, partition_key_idx, num_partitions, cudf::get_default_stream(), *mem_space);
  }
  validate_hash_partition(*input_batch, output_batches, num_partitions);
}

TEST_CASE("Hash partition with num partitions larger than input size", "[operator][hash_partition]")
{
  auto* mem_space                           = get_shared_mem_space();
  constexpr size_t num_input_rows           = 10;
  constexpr size_t num_partitions           = 20;
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<int> partition_key_idx        = {0, 1};
  std::vector<std::optional<std::pair<int, int>>> ranges(column_types.size(), std::nullopt);

  auto input_batch =
    create_batch_with_random_data(num_input_rows, column_types, ranges, *mem_space);
  std::vector<std::shared_ptr<data_batch>> output_batches;
  {
    auto ro        = input_batch->to_read_only();
    output_batches = gpu_partition_impl::hash_partition(
      ro, partition_key_idx, num_partitions, cudf::get_default_stream(), *mem_space);
  }
  validate_hash_partition(*input_batch, output_batches, num_partitions);
}

namespace {

void validate_evenly_partition(data_batch& input_batch,
                               const std::vector<std::shared_ptr<data_batch>>& output_batches,
                               int num_partitions)
{
  cudf::table_view input_table_view = sirius::get_cudf_table_view(input_batch);
  std::vector<cudf::table_view> output_table_views;
  for (const auto& output_batch : output_batches) {
    output_table_views.push_back(sirius::get_cudf_table_view(*output_batch));
  }

  // Check metadata
  REQUIRE(output_batches.size() == static_cast<size_t>(num_partitions));
  int actual_num_rows = 0;
  std::unordered_map<int, int> partition_num_rows_cnt;
  for (const auto& output_table : output_table_views) {
    ++partition_num_rows_cnt[output_table.num_rows()];
    actual_num_rows += output_table.num_rows();
    REQUIRE(output_table.num_columns() == input_table_view.num_columns());
    for (int c = 0; c < output_table.num_columns(); ++c) {
      REQUIRE(output_table.column(c).type().id() == input_table_view.column(c).type().id());
    }
  }
  REQUIRE(actual_num_rows == input_table_view.num_rows());
  REQUIRE(partition_num_rows_cnt[input_table_view.num_rows() / num_partitions + 1] ==
          input_table_view.num_rows() % num_partitions);
  REQUIRE(partition_num_rows_cnt[input_table_view.num_rows() / num_partitions] ==
          num_partitions - input_table_view.num_rows() % num_partitions);

  // Check data
  std::vector<std::vector<int64_t>> h_input_rows;
  copy_data_to_host_by_rows(input_table_view, h_input_rows);
  std::vector<std::vector<std::vector<int64_t>>> h_output_rows(num_partitions);
  for (int i = 0; i < num_partitions; ++i) {
    copy_data_to_host_by_rows(output_table_views[i], h_output_rows[i]);
  }

  std::multiset<std::vector<int64_t>> output_set;
  for (const auto& partition : h_output_rows) {
    output_set.insert(partition.begin(), partition.end());
  }
  std::multiset<std::vector<int64_t>> input_set(h_input_rows.begin(), h_input_rows.end());
  REQUIRE(input_set == output_set);
}

}  // namespace

TEST_CASE("Evenly partition basic", "[operator][evenly_partition]")
{
  auto* mem_space                           = get_shared_mem_space();
  constexpr size_t num_input_rows           = 100;
  constexpr size_t num_partitions           = 4;
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<std::optional<std::pair<int, int>>> ranges(column_types.size(), std::nullopt);

  auto input_batch =
    create_batch_with_random_data(num_input_rows, column_types, ranges, *mem_space);
  std::vector<std::shared_ptr<data_batch>> output_batches;
  {
    auto ro        = input_batch->to_read_only();
    output_batches = gpu_partition_impl::evenly_partition(
      ro, num_partitions, cudf::get_default_stream(), *mem_space);
  }
  validate_evenly_partition(*input_batch, output_batches, num_partitions);
}

TEST_CASE("Evenly partition basic with empty input", "[operator][evenly_partition]")
{
  auto* mem_space                           = get_shared_mem_space();
  constexpr size_t num_input_rows           = 0;
  constexpr size_t num_partitions           = 4;
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<std::optional<std::pair<int, int>>> ranges(column_types.size(), std::nullopt);

  auto input_batch =
    create_batch_with_random_data(num_input_rows, column_types, ranges, *mem_space);
  std::vector<std::shared_ptr<data_batch>> output_batches;
  {
    auto ro        = input_batch->to_read_only();
    output_batches = gpu_partition_impl::evenly_partition(
      ro, num_partitions, cudf::get_default_stream(), *mem_space);
  }
  validate_evenly_partition(*input_batch, output_batches, num_partitions);
}

TEST_CASE("Evenly partition basic with num partitions larger than input size",
          "[operator][evenly_partition]")
{
  auto* mem_space                           = get_shared_mem_space();
  constexpr size_t num_input_rows           = 10;
  constexpr size_t num_partitions           = 20;
  std::vector<cudf::data_type> column_types = {cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64},
                                               cudf::data_type{cudf::type_id::INT32},
                                               cudf::data_type{cudf::type_id::INT64}};
  std::vector<std::optional<std::pair<int, int>>> ranges(column_types.size(), std::nullopt);

  auto input_batch =
    create_batch_with_random_data(num_input_rows, column_types, ranges, *mem_space);
  std::vector<std::shared_ptr<data_batch>> output_batches;
  {
    auto ro        = input_batch->to_read_only();
    output_batches = gpu_partition_impl::evenly_partition(
      ro, num_partitions, cudf::get_default_stream(), *mem_space);
  }
  validate_evenly_partition(*input_batch, output_batches, num_partitions);
}

// ---------------------------------------------------------------------------------------------
// hash_partition_coalesce
// ---------------------------------------------------------------------------------------------

namespace {

using host_cell = std::optional<std::string>;  ///< nullopt == NULL
using host_row  = std::vector<host_cell>;

namespace op_utils = sirius::test::operator_utils;

/// Host copy of `col` as cells, one per row (NULLs are applied by the caller).
template <typename T>
std::vector<host_cell> column_cells(const cudf::column_view& col)
{
  auto const values = op_utils::copy_column_to_host<T>(col);
  std::vector<host_cell> cells;
  cells.reserve(values.size());
  for (auto const& v : values) {
    if constexpr (std::is_same_v<T, std::string>) {
      cells.emplace_back(v);
    } else {
      cells.emplace_back(std::to_string(v));
    }
  }
  return cells;
}

/// Pull a table to host as rows of nullable cells (INT32 / INT64 / STRING columns).
std::vector<host_row> table_to_host_rows(cudf::table_view table)
{
  cudf::get_default_stream().synchronize();
  std::vector<std::vector<host_cell>> h_cols;
  for (int c = 0; c < table.num_columns(); ++c) {
    const auto& col = table.column(c);
    switch (col.type().id()) {
      case cudf::type_id::INT32: h_cols.push_back(column_cells<int32_t>(col)); break;
      case cudf::type_id::INT64: h_cols.push_back(column_cells<int64_t>(col)); break;
      case cudf::type_id::STRING: h_cols.push_back(column_cells<std::string>(col)); break;
      default:
        throw std::runtime_error("Unsupported cudf::data_type in `table_to_host_rows()`: " +
                                 std::to_string(static_cast<int>(col.type().id())));
    }
    auto valid = op_utils::copy_validity_to_host(col);  // all-true without a null mask
    for (size_t r = 0; r < valid.size(); ++r) {
      if (!valid[r]) { h_cols[c][r] = std::nullopt; }
    }
  }
  std::vector<host_row> rows(table.num_rows(), host_row(table.num_columns()));
  for (int c = 0; c < table.num_columns(); ++c) {
    for (int r = 0; r < table.num_rows(); ++r) {
      rows[r][c] = std::move(h_cols[c][r]);
    }
  }
  return rows;
}

/**
 * @brief Create an idle batch with random data, optionally nulling every `null_every`-th row
 *        (starting at row 0) of the columns listed in `nullable_cols`.
 */
std::shared_ptr<data_batch> create_coalesce_input(
  int num_rows,
  const std::vector<cudf::data_type>& column_types,
  std::vector<std::optional<std::pair<int, int>>> ranges,
  memory_space& mem_space,
  const std::vector<int>& nullable_cols = {},
  int null_every                        = 3)
{
  auto stream = cudf::get_default_stream();
  ranges.resize(column_types.size());
  for (auto& range : ranges) {
    if (!range.has_value()) { range = {0, 4}; }
  }
  auto table = create_cudf_table_with_random_data(
    num_rows, column_types, ranges, stream, mem_space.get_default_allocator());
  for (int c : nullable_cols) {
    std::vector<cudf::bitmask_type> h_mask(
      cudf::bitmask_allocation_size_bytes(num_rows) / sizeof(cudf::bitmask_type), 0);
    cudf::size_type null_count = 0;
    for (int r = 0; r < num_rows; ++r) {
      if (r % null_every == 0) {
        ++null_count;
      } else {
        cudf::set_bit_unsafe(h_mask.data(), r);
      }
    }
    rmm::device_buffer mask(h_mask.data(),
                            h_mask.size() * sizeof(cudf::bitmask_type),
                            stream,
                            mem_space.get_default_allocator());
    stream.synchronize();
    table->get_column(c).set_null_mask(std::move(mask), null_count);
  }
  return sirius::make_data_batch(
    std::move(table), mem_space, stream, sirius::telemetry::batch_telemetry_info{});
}

/**
 * @brief Core oracle: destination p of `hash_partition_coalesce` must be input 0's slice, then
 *        input 1's slice, ..., where input i's slice holds exactly the rows `hash_partition`
 *        sends to p for input i. Within one input's slice rows are compared as a multiset:
 *        `cudf::hash_partition` assigns intra-partition positions with shared-memory atomics, so
 *        that order differs between calls even on identical input. Also checks that the inputs
 *        are unchanged by the call.
 */
void check_coalesce_matches_hash_partition(
  const std::vector<std::shared_ptr<data_batch>>& inputs,
  const std::vector<int>& partition_key_idx,
  const std::vector<cudf::data_type>& cast_types,
  int num_partitions,
  memory_space& mem_space,
  std::optional<rmm::cuda_stream_view> coalesce_stream = {})
{
  auto stream = cudf::get_default_stream();

  // Snapshot inputs and build the oracle from the existing per-input hash_partition.
  std::vector<std::vector<host_row>> input_snapshots;
  // expected[p][i]: rows of input i that hash_partition sends to destination p (sorted).
  std::vector<std::vector<std::vector<host_row>>> expected(
    num_partitions, std::vector<std::vector<host_row>>(inputs.size()));
  for (const auto& input : inputs) {
    input_snapshots.push_back(table_to_host_rows(sirius::get_cudf_table_view(*input)));
    std::vector<std::shared_ptr<data_batch>> per_input;
    {
      auto ro   = input->to_read_only();
      per_input = gpu_partition_impl::hash_partition(
        ro, partition_key_idx, cast_types, num_partitions, stream, mem_space);
    }
    REQUIRE(per_input.size() == static_cast<size_t>(num_partitions));
    for (int p = 0; p < num_partitions; ++p) {
      auto rows = table_to_host_rows(sirius::get_cudf_table_view(*per_input[p]));
      std::sort(rows.begin(), rows.end());
      expected[p][input_snapshots.size() - 1] = std::move(rows);
    }
  }

  std::vector<std::shared_ptr<data_batch>> outputs;
  {
    std::vector<read_only_data_batch> ro_inputs;
    ro_inputs.reserve(inputs.size());
    for (const auto& input : inputs) {
      ro_inputs.push_back(input->to_read_only());
    }
    auto call_stream = coalesce_stream.value_or(stream);
    outputs          = gpu_partition_impl::hash_partition_coalesce(
      ro_inputs, partition_key_idx, cast_types, num_partitions, call_stream, mem_space);
    call_stream.synchronize();
  }

  // Schema and contents per destination.
  auto input_view = sirius::get_cudf_table_view(*inputs.front());
  REQUIRE(outputs.size() == static_cast<size_t>(num_partitions));
  size_t total_rows = 0;
  for (int p = 0; p < num_partitions; ++p) {
    REQUIRE(outputs[p] != nullptr);
    auto out_view = sirius::get_cudf_table_view(*outputs[p]);
    REQUIRE(out_view.num_columns() == input_view.num_columns());
    for (int c = 0; c < out_view.num_columns(); ++c) {
      REQUIRE(out_view.column(c).type().id() == input_view.column(c).type().id());
    }
    auto actual = table_to_host_rows(out_view);
    total_rows += actual.size();
    size_t expected_rows = 0;
    for (const auto& segment : expected[p]) {
      expected_rows += segment.size();
    }
    REQUIRE(actual.size() == expected_rows);
    auto segment_begin = actual.begin();
    for (size_t i = 0; i < inputs.size(); ++i) {
      INFO("destination " << p << ", input " << i);
      auto segment_end = segment_begin + static_cast<std::ptrdiff_t>(expected[p][i].size());
      std::vector<host_row> segment(segment_begin, segment_end);
      std::sort(segment.begin(), segment.end());
      REQUIRE(segment == expected[p][i]);
      segment_begin = segment_end;
    }
  }
  size_t expected_total = 0;
  for (const auto& snapshot : input_snapshots) {
    expected_total += snapshot.size();
  }
  REQUIRE(total_rows == expected_total);

  // Immutability: every input is still valid and unchanged.
  for (size_t i = 0; i < inputs.size(); ++i) {
    REQUIRE(inputs[i] != nullptr);
    REQUIRE(table_to_host_rows(sirius::get_cudf_table_view(*inputs[i])) == input_snapshots[i]);
  }
}

const std::vector<cudf::data_type> k_mixed_types = {cudf::data_type{cudf::type_id::INT32},
                                                    cudf::data_type{cudf::type_id::INT64},
                                                    cudf::data_type{cudf::type_id::STRING},
                                                    cudf::data_type{cudf::type_id::INT32}};

}  // namespace

TEST_CASE("Hash partition coalesce matches per-input hash_partition for k = 2..8",
          "[operator][hash_partition][partition_coalesce]")
{
  auto* mem_space                   = get_shared_mem_space();
  constexpr int num_parts           = 5;
  std::vector<int> key_idx          = {0};
  const std::vector<int> row_counts = {37, 0, 100, 1, 64, 250, 13, 77};
  for (int k = 2; k <= 8; ++k) {
    INFO("k = " << k);
    std::vector<std::shared_ptr<data_batch>> inputs;
    for (int i = 0; i < k; ++i) {
      // Small value ranges give duplicated keys; nulls in key (col 0) and payload (cols 1, 2).
      inputs.push_back(
        create_coalesce_input(row_counts[i],
                              k_mixed_types,
                              {std::pair{0, 9}, std::nullopt, std::pair{0, 6}, std::nullopt},
                              *mem_space,
                              {0, 1, 2},
                              3 + i));
    }
    check_coalesce_matches_hash_partition(inputs, key_idx, {}, num_parts, *mem_space);
  }
}

TEST_CASE("Hash partition coalesce with cast keys",
          "[operator][hash_partition][partition_coalesce]")
{
  auto* mem_space = get_shared_mem_space();
  std::vector<std::shared_ptr<data_batch>> inputs;
  for (int rows : {50, 80, 0, 31}) {
    inputs.push_back(
      create_coalesce_input(rows,
                            k_mixed_types,
                            {std::pair{0, 20}, std::nullopt, std::nullopt, std::nullopt},
                            *mem_space,
                            {0}));
  }
  // INT32 key column hashed as INT64 (as a mixed-type join condition would request).
  std::vector<cudf::data_type> cast_types = {cudf::data_type{cudf::type_id::INT64}};
  check_coalesce_matches_hash_partition(inputs, {0}, cast_types, 4, *mem_space);
  // Mixed: first key cast, second key hashed as-is.
  std::vector<cudf::data_type> mixed_cast_types = {cudf::data_type{cudf::type_id::INT64},
                                                   cudf::data_type{cudf::type_id::EMPTY}};
  check_coalesce_matches_hash_partition(inputs, {0, 1}, mixed_cast_types, 6, *mem_space);
}

TEST_CASE("Hash partition coalesce with empty inputs in the group",
          "[operator][hash_partition][partition_coalesce]")
{
  auto* mem_space = get_shared_mem_space();
  SECTION("some inputs empty")
  {
    std::vector<std::shared_ptr<data_batch>> inputs;
    for (int rows : {0, 40, 0, 60, 0}) {
      inputs.push_back(create_coalesce_input(rows, k_mixed_types, {}, *mem_space));
    }
    check_coalesce_matches_hash_partition(inputs, {0, 1}, {}, 4, *mem_space);
  }
  SECTION("all inputs empty")
  {
    std::vector<std::shared_ptr<data_batch>> inputs;
    for (int i = 0; i < 3; ++i) {
      inputs.push_back(create_coalesce_input(0, k_mixed_types, {}, *mem_space));
    }
    check_coalesce_matches_hash_partition(inputs, {0}, {}, 4, *mem_space);
  }
}

TEST_CASE("Hash partition coalesce with all-same-key skew",
          "[operator][hash_partition][partition_coalesce]")
{
  auto* mem_space = get_shared_mem_space();
  std::vector<std::shared_ptr<data_batch>> inputs;
  for (int rows : {100, 30, 70}) {
    inputs.push_back(
      create_coalesce_input(rows,
                            k_mixed_types,
                            {std::pair{7, 7}, std::pair{1, 1}, std::nullopt, std::nullopt},
                            *mem_space));
  }
  check_coalesce_matches_hash_partition(inputs, {0, 1}, {}, 8, *mem_space);
}

TEST_CASE("Hash partition coalesce with num partitions larger than total rows",
          "[operator][hash_partition][partition_coalesce]")
{
  auto* mem_space = get_shared_mem_space();
  std::vector<std::shared_ptr<data_batch>> inputs;
  for (int rows : {3, 0, 4}) {
    inputs.push_back(create_coalesce_input(rows, k_mixed_types, {}, *mem_space, {2}));
  }
  check_coalesce_matches_hash_partition(inputs, {0}, {}, 20, *mem_space);
}

TEST_CASE("Hash partition coalesce with a multi-column key",
          "[operator][hash_partition][partition_coalesce]")
{
  auto* mem_space = get_shared_mem_space();
  std::vector<std::shared_ptr<data_batch>> inputs;
  for (int rows : {90, 45, 120}) {
    inputs.push_back(create_coalesce_input(rows, k_mixed_types, {}, *mem_space, {1, 3}));
  }
  check_coalesce_matches_hash_partition(inputs, {0, 1, 2, 3}, {}, 7, *mem_space);
}

TEST_CASE("Hash partition coalesce with a single input equals hash_partition",
          "[operator][hash_partition][partition_coalesce]")
{
  auto* mem_space                                 = get_shared_mem_space();
  std::vector<std::shared_ptr<data_batch>> inputs = {
    create_coalesce_input(200, k_mixed_types, {}, *mem_space, {0, 2})};
  check_coalesce_matches_hash_partition(inputs, {0, 1}, {}, 4, *mem_space);
  check_coalesce_matches_hash_partition(
    inputs, {0}, {cudf::data_type{cudf::type_id::INT64}}, 3, *mem_space);
}

TEST_CASE("Hash partition coalesce with invalid input",
          "[operator][hash_partition][partition_coalesce]")
{
  auto* mem_space = get_shared_mem_space();
  auto stream     = cudf::get_default_stream();
  SECTION("empty inputs")
  {
    std::vector<read_only_data_batch> no_inputs;
    REQUIRE_THROWS_AS(
      gpu_partition_impl::hash_partition_coalesce(no_inputs, {0}, {}, 4, stream, *mem_space),
      std::runtime_error);
  }
  SECTION("num_partitions < 2")
  {
    auto input = create_coalesce_input(10, k_mixed_types, {}, *mem_space);
    std::vector<read_only_data_batch> ro_inputs;
    ro_inputs.push_back(input->to_read_only());
    REQUIRE_THROWS_AS(
      gpu_partition_impl::hash_partition_coalesce(ro_inputs, {0}, {}, 1, stream, *mem_space),
      std::runtime_error);
  }
  SECTION("inputs with different column counts")
  {
    auto wide   = create_coalesce_input(10, k_mixed_types, {}, *mem_space);
    auto narrow = create_coalesce_input(
      10,
      {cudf::data_type{cudf::type_id::INT32}, cudf::data_type{cudf::type_id::INT64}},
      {},
      *mem_space);
    std::vector<read_only_data_batch> ro_inputs;
    ro_inputs.push_back(wide->to_read_only());
    ro_inputs.push_back(narrow->to_read_only());
    REQUIRE_THROWS_AS(
      gpu_partition_impl::hash_partition_coalesce(ro_inputs, {0}, {}, 4, stream, *mem_space),
      std::runtime_error);
  }
  SECTION("target memory space differs from the inputs' space")
  {
    auto* host_space = get_shared_manager().get_memory_space(Tier::HOST, 0);
    REQUIRE(host_space != nullptr);
    auto input = create_coalesce_input(10, k_mixed_types, {}, *mem_space);
    std::vector<read_only_data_batch> ro_inputs;
    ro_inputs.push_back(input->to_read_only());
    REQUIRE_THROWS_AS(
      gpu_partition_impl::hash_partition_coalesce(ro_inputs, {0}, {}, 4, stream, *host_space),
      std::runtime_error);
  }
}

namespace {

/// Run hash_partition_coalesce over `inputs` on the default stream and return the outputs.
std::vector<std::shared_ptr<data_batch>> run_coalesce(
  const std::vector<std::shared_ptr<data_batch>>& inputs,
  const std::vector<int>& partition_key_idx,
  int num_partitions,
  memory_space& mem_space)
{
  std::vector<read_only_data_batch> ro_inputs;
  ro_inputs.reserve(inputs.size());
  for (const auto& input : inputs) {
    ro_inputs.push_back(input->to_read_only());
  }
  auto outputs = gpu_partition_impl::hash_partition_coalesce(
    ro_inputs, partition_key_idx, {}, num_partitions, cudf::get_default_stream(), mem_space);
  cudf::get_default_stream().synchronize();
  return outputs;
}

/// Host rows of every output partition, each partition sorted (membership-only comparison).
std::vector<std::vector<host_row>> sorted_partitions(
  const std::vector<std::shared_ptr<data_batch>>& outputs)
{
  std::vector<std::vector<host_row>> parts;
  for (const auto& out : outputs) {
    auto rows = table_to_host_rows(sirius::get_cudf_table_view(*out));
    std::sort(rows.begin(), rows.end());
    parts.push_back(std::move(rows));
  }
  return parts;
}

}  // namespace

TEST_CASE("Hash partition coalesce on a non-default stream with a wide table",
          "[operator][hash_partition][partition_coalesce]")
{
  // A wide table (12 columns, strings and nulls mixed in) so per-column early release of the
  // private reordered columns happens many times, on a stream other than the default one.
  auto* mem_space = get_shared_mem_space();
  std::vector<cudf::data_type> wide_types;
  for (int c = 0; c < 12; ++c) {
    switch (c % 3) {
      case 0: wide_types.emplace_back(cudf::type_id::INT32); break;
      case 1: wide_types.emplace_back(cudf::type_id::INT64); break;
      default: wide_types.emplace_back(cudf::type_id::STRING); break;
    }
  }
  std::vector<std::optional<std::pair<int, int>>> ranges(wide_types.size(), std::pair{0, 1000});
  ranges[0] = std::pair{0, 500};
  std::vector<std::shared_ptr<data_batch>> inputs;
  for (int rows : {3000, 1, 4500, 0, 2048}) {
    inputs.push_back(create_coalesce_input(rows, wide_types, ranges, *mem_space, {0, 4, 5, 11}, 7));
  }
  rmm::cuda_stream side_stream;
  check_coalesce_matches_hash_partition(inputs, {0, 1}, {}, 16, *mem_space, side_stream.view());
}

TEST_CASE("Hash partition coalesce with a string key column",
          "[operator][hash_partition][partition_coalesce]")
{
  auto* mem_space = get_shared_mem_space();
  std::vector<std::shared_ptr<data_batch>> inputs;
  for (int rows : {60, 0, 140, 25}) {
    // Column 2 is the STRING key; nulls in the key and in an INT32 payload.
    inputs.push_back(create_coalesce_input(
      rows, k_mixed_types, {std::nullopt, std::nullopt, std::pair{0, 15}}, *mem_space, {2, 3}, 4));
  }
  SECTION("string key alone")
  {
    check_coalesce_matches_hash_partition(inputs, {2}, {}, 5, *mem_space);
  }
  SECTION("string + integer key")
  {
    check_coalesce_matches_hash_partition(inputs, {2, 0}, {}, 3, *mem_space);
  }
}

TEST_CASE("Hash partition coalesce outputs outlive their inputs",
          "[operator][hash_partition][partition_coalesce]")
{
  auto* mem_space = get_shared_mem_space();
  std::vector<std::shared_ptr<data_batch>> inputs;
  std::multiset<host_row> all_input_rows;
  for (int rows : {80, 120, 40}) {
    inputs.push_back(create_coalesce_input(rows, k_mixed_types, {}, *mem_space, {1, 2}));
    auto snap = table_to_host_rows(sirius::get_cudf_table_view(*inputs.back()));
    all_input_rows.insert(snap.begin(), snap.end());
  }
  auto outputs = run_coalesce(inputs, {0}, 6, *mem_space);
  auto before  = sorted_partitions(outputs);

  // Outputs must own their data: dropping every input must not affect them.
  inputs.clear();
  auto after = sorted_partitions(outputs);
  REQUIRE(after == before);

  std::multiset<host_row> all_output_rows;
  for (const auto& part : after) {
    all_output_rows.insert(part.begin(), part.end());
  }
  REQUIRE(all_output_rows == all_input_rows);
}

TEST_CASE("Hash partition coalesce is co-partitioned with a hash_partition sibling",
          "[operator][hash_partition][partition_coalesce]")
{
  // Join usage: one join side is coalesced, the other is partitioned per batch with
  // hash_partition. Every key value must land in the same destination index on both sides.
  auto* mem_space                                        = get_shared_mem_space();
  constexpr int num_parts                                = 8;
  const std::vector<int> key_idx                         = {0};
  std::vector<std::optional<std::pair<int, int>>> ranges = {std::pair{0, 50}};

  std::vector<std::shared_ptr<data_batch>> coalesced_side;
  for (int rows : {200, 150, 0, 300}) {
    coalesced_side.push_back(create_coalesce_input(rows, k_mixed_types, ranges, *mem_space, {0}));
  }
  auto coalesced = run_coalesce(coalesced_side, key_idx, num_parts, *mem_space);

  // key cell (col 0, possibly NULL) -> destinations it appeared in.
  std::map<host_cell, std::set<int>> key_dest;
  for (int p = 0; p < num_parts; ++p) {
    for (const auto& row : table_to_host_rows(sirius::get_cudf_table_view(*coalesced[p]))) {
      key_dest[row[0]].insert(p);
    }
  }
  for (int rows : {250, 90}) {
    auto sibling = create_coalesce_input(rows, k_mixed_types, ranges, *mem_space, {0});
    std::vector<std::shared_ptr<data_batch>> parts;
    {
      auto ro = sibling->to_read_only();
      parts   = gpu_partition_impl::hash_partition(
        ro, key_idx, num_parts, cudf::get_default_stream(), *mem_space);
    }
    for (int p = 0; p < num_parts; ++p) {
      for (const auto& row : table_to_host_rows(sirius::get_cudf_table_view(*parts[p]))) {
        key_dest[row[0]].insert(p);
      }
    }
  }
  REQUIRE(key_dest.size() > 1);
  for (const auto& [key, dests] : key_dest) {
    INFO("key " << (key.has_value() ? *key : std::string("NULL")));
    REQUIRE(dests.size() == 1);
  }
}

TEST_CASE("Hash partition coalesce partition membership is stable across calls",
          "[operator][hash_partition][partition_coalesce]")
{
  auto* mem_space = get_shared_mem_space();
  std::vector<std::shared_ptr<data_batch>> inputs;
  for (int rows : {500, 333, 1}) {
    inputs.push_back(
      create_coalesce_input(rows, k_mixed_types, {std::pair{0, 100}}, *mem_space, {0, 2}, 5));
  }
  auto first  = sorted_partitions(run_coalesce(inputs, {0, 2}, 9, *mem_space));
  auto second = sorted_partitions(run_coalesce(inputs, {0, 2}, 9, *mem_space));
  REQUIRE(first == second);
}

TEST_CASE("Hash partition coalesce peak memory stays within the no-history estimate",
          "[operator][hash_partition][partition_coalesce][coalesce_peak_memory]")
{
  // COALESCE's no-history estimate in sirius_physical_partition is `stats.bytes * 2` (the private
  // reordered tables plus the outputs; the resident inputs are charged separately). Measure the
  // real peak of one k > 1 call on a wide multi-column input through the GPU space's own
  // per-stream allocation tracking, which also sees cudf's internal scratch because the space's
  // allocator is cudf's current device resource. Keys are not cast: cast-key columns are not
  // covered by the 2x estimate.
  auto* mem_space = get_shared_mem_space();
  auto* tracker   = mem_space->get_memory_resource_as<reservation_aware_resource_adaptor>();
  REQUIRE(tracker != nullptr);

  std::vector<cudf::data_type> wide_types;
  for (int c = 0; c < 12; ++c) {
    switch (c % 3) {
      case 0: wide_types.emplace_back(cudf::type_id::INT32); break;
      case 1: wide_types.emplace_back(cudf::type_id::INT64); break;
      default: wide_types.emplace_back(cudf::type_id::STRING); break;
    }
  }
  std::vector<std::optional<std::pair<int, int>>> ranges(wide_types.size(), std::pair{0, 100000});
  std::vector<std::shared_ptr<data_batch>> inputs;
  for (int rows : {40000, 25000, 60000, 10000}) {
    inputs.push_back(create_coalesce_input(rows, wide_types, ranges, *mem_space, {0, 2, 7}, 5));
  }
  cudf::get_default_stream().synchronize();

  std::size_t input_bytes = 0;
  std::vector<read_only_data_batch> ro_inputs;
  for (const auto& input : inputs) {
    ro_inputs.push_back(input->to_read_only());
    input_bytes += ro_inputs.back().get_data()->get_size_in_bytes();
  }
  REQUIRE(input_bytes > 0);
  const std::size_t estimate = input_bytes * 2;

  // A fresh stream with its own reservation gives a tracker whose peak counts only this call.
  // Declaration order makes the outputs free first, then the tracker reset, then the stream.
  rmm::cuda_stream measure_stream;
  auto reservation = mem_space->make_reservation_or_null(estimate);
  REQUIRE(reservation != nullptr);
  REQUIRE(tracker->attach_reservation_to_tracker(measure_stream.view(), std::move(reservation)));
  struct tracker_reset {
    reservation_aware_resource_adaptor* tracker;
    rmm::cuda_stream_view stream;
    ~tracker_reset()
    {
      stream.synchronize();
      tracker->reset_stream_reservation(stream);
    }
  } reset_guard{tracker, measure_stream.view()};
  REQUIRE(tracker->get_allocated_bytes(measure_stream.view()) == 0);

  auto outputs = gpu_partition_impl::hash_partition_coalesce(
    ro_inputs, {0, 1}, {}, 8, measure_stream.view(), *mem_space);
  measure_stream.synchronize();

  const std::size_t peak   = tracker->get_peak_allocated_bytes(measure_stream.view());
  std::size_t output_bytes = 0;
  for (const auto& out : outputs) {
    output_bytes += out->to_read_only().get_data()->get_size_in_bytes();
  }
  INFO("input_bytes=" << input_bytes << " output_bytes=" << output_bytes << " peak=" << peak
                      << " estimate=" << estimate);
  // The outputs alone are about the input's size, so a peak below them means nothing was tracked.
  REQUIRE(peak >= output_bytes);
  REQUIRE(peak <= estimate);
}
