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
#include "op/sirius_physical_exchange_sink.hpp"
#include "operator/operator_test_utils.hpp"
#include "operator/operator_type_traits.hpp"
#include "operator/partition_test_utils.hpp"
#include "scan/test_utils.hpp"
#include "utils/data_utils.hpp"
#include "utils/scan_resource_test_utils.hpp"
#include "utils/utils.hpp"

#include <cudf/copying.hpp>
#include <cudf/partitioning.hpp>
#include <cudf/unary.hpp>

#include <cuda/memory_resource>

#include <cucascade/memory/memory_space.hpp>

#include <limits>
#include <map>

using namespace sirius;
using namespace cucascade;
using namespace cucascade::memory;
using namespace sirius::op;

namespace {

memory_space* get_shared_mem_space()
{
  static auto manager = initialize_memory_manager();
  return manager->get_memory_space(Tier::GPU, 0);
}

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

TEST_CASE("Hash partition releases reordered columns while retaining shared input",
          "[operator][hash_partition][partition_memory]")
{
  auto const column_count = GENERATE(1, 4, 8);
  auto const stream       = cudf::get_default_stream();
  sirius::test::tracked_scan_resource tracked{get_shared_mem_space()->get_default_allocator(),
                                              stream};
  memory_space space{gpu_memory_space_config{.device_id       = 0,
                                             .memory_capacity = std::size_t{1} << 30,
                                             .mr_factory_fn   = [tracked](int, std::size_t) {
                                               return ::cuda::mr::any_device_resource{tracked};
                                             }}};
  constexpr int rows       = 65536;
  constexpr int partitions = 8;
  std::vector<cudf::data_type> types(column_count, cudf::data_type{cudf::type_id::INT64});
  std::vector<std::optional<std::pair<int, int>>> ranges(column_count, std::nullopt);
  auto batch       = create_batch_with_random_data(rows, types, ranges, space);
  auto other_owner = batch;
  auto ro          = batch->to_read_only();
  auto const input = get_cudf_table_view(ro);
  std::vector<std::vector<int64_t>> original;
  copy_data_to_host_by_rows(input, original);
  auto const input_bytes = tracked.state->live;

  // Reference the original whole-table cloning strategy with the same allocator and input.
  std::vector<std::vector<std::vector<int64_t>>> expected(partitions);
  tracked.state->peak = input_bytes;
  {
    auto reordered = cudf::hash_partition(input,
                                          {0},
                                          partitions,
                                          cudf::hash_id::HASH_MURMUR3,
                                          cudf::DEFAULT_HASH_SEED,
                                          stream,
                                          space.get_default_allocator());
    std::vector<cudf::size_type> indices;
    for (int i = 0; i < partitions; ++i) {
      indices.push_back(reordered.second[i]);
      indices.push_back(i + 1 == partitions ? rows : reordered.second[i + 1]);
    }
    auto views = cudf::slice(reordered.first->view(), indices, stream);
    std::vector<std::unique_ptr<cudf::table>> outputs;
    for (int i = 0; i < partitions; ++i) {
      outputs.push_back(
        std::make_unique<cudf::table>(views[i], stream, space.get_default_allocator()));
      copy_data_to_host_by_rows(outputs.back()->view(), expected[i]);
      std::sort(expected[i].begin(), expected[i].end());
    }
  }
  auto const reference_peak = tracked.state->peak;
  REQUIRE(tracked.state->live == input_bytes);
  tracked.state->peak = input_bytes;
  {
    auto outputs           = gpu_partition_impl::hash_partition(ro, {0}, partitions, stream, space);
    auto const column_peak = tracked.state->peak;
    INFO("columns=" << column_count << " input=" << input_bytes
                    << " reference_peak=" << reference_peak << " column_peak=" << column_peak);
    // Counts payload allocations through the space; cuDF's global scratch resource is separate.
    CHECK(reference_peak >= 3 * input_bytes);
    CHECK(column_peak <= 2 * input_bytes + input_bytes / column_count + 65536);
    if (column_count > 1) { CHECK(column_peak < reference_peak); }
    sirius_physical_partition partitioner(
      duckdb::vector<logical_type>(column_count, logical_type::make(type_id::BIGINT)),
      rows,
      partition_spec{{0}});
    partitioner.set_fixed_layout(sirius::test::operator_utils::fixed_hash_layout(partitions));
    auto const reservation = partitioner.no_history_peak_memory_estimate({1, input_bytes});
    // The reservation excludes the resident input, even when another owner retains it.
    CHECK(reservation >= column_peak - input_bytes);
    if (column_count > 1) { CHECK(reservation < 2 * input_bytes); }
    REQUIRE(outputs.size() == partitions);
    for (int i = 0; i < partitions; ++i) {
      std::vector<std::vector<int64_t>> actual;
      copy_data_to_host_by_rows(get_cudf_table_view(*outputs[i]), actual);
      std::sort(actual.begin(), actual.end());
      CHECK(actual == expected[i]);
    }
  }
  CHECK(tracked.state->live == input_bytes);
  std::vector<std::vector<int64_t>> after;
  copy_data_to_host_by_rows(get_cudf_table_view(*other_owner), after);
  CHECK(after == original);
  CHECK_FALSE(tracked.state->wrong_stream);
}

TEST_CASE("Hash partition allocation failures preserve input for retry",
          "[operator][hash_partition][partition_memory]")
{
  auto const stream = cudf::get_default_stream();
  sirius::test::tracked_scan_resource tracked{get_shared_mem_space()->get_default_allocator(),
                                              stream};
  memory_space space{gpu_memory_space_config{.device_id       = 0,
                                             .memory_capacity = std::size_t{1} << 30,
                                             .mr_factory_fn   = [tracked](int, std::size_t) {
                                               return ::cuda::mr::any_device_resource{tracked};
                                             }}};
  std::vector<cudf::data_type> types(4, cudf::data_type{cudf::type_id::INT64});
  std::vector<std::optional<std::pair<int, int>>> ranges(types.size(), std::nullopt);
  auto batch               = create_batch_with_random_data(128, types, ranges, space);
  auto ro                  = batch->to_read_only();
  auto const original_view = get_cudf_table_view(ro);
  std::vector<std::vector<int64_t>> original;
  copy_data_to_host_by_rows(original_view, original);
  auto const input_bytes  = tracked.state->live;
  tracked.state->attempts = 0;
  {
    auto outputs = gpu_partition_impl::hash_partition(ro, {0, 1}, 4, stream, space);
    validate_hash_partition(*batch, outputs, 4);
  }
  auto const allocation_count = tracked.state->attempts;
  REQUIRE(allocation_count > types.size());
  REQUIRE(tracked.state->live == input_bytes);
  // Includes failures after previous reordered columns have already been freed.
  for (std::size_t fail_at = 0; fail_at < allocation_count; ++fail_at) {
    CAPTURE(fail_at);
    tracked.state->attempts = 0;
    tracked.state->fail_at  = fail_at;
    REQUIRE_THROWS_AS(gpu_partition_impl::hash_partition(ro, {0, 1}, 4, stream, space),
                      rmm::out_of_memory);
    stream.sync();
    REQUIRE(tracked.state->live == input_bytes);
    auto const after_view = get_cudf_table_view(ro);
    for (int c = 0; c < original_view.num_columns(); ++c) {
      CHECK(after_view.column(c).head<int64_t>() == original_view.column(c).head<int64_t>());
    }
    std::vector<std::vector<int64_t>> after;
    copy_data_to_host_by_rows(after_view, after);
    REQUIRE(after == original);
    tracked.state->fail_at = std::numeric_limits<std::size_t>::max();
    {
      auto retry = gpu_partition_impl::hash_partition(ro, {0, 1}, 4, stream, space);
      validate_hash_partition(*batch, retry, 4);
    }
    REQUIRE(tracked.state->live == input_bytes);
  }
}

TEST_CASE("Hash partition column cloning preserves nulls strings and cast-key routing",
          "[operator][hash_partition]")
{
  using namespace sirius::test::operator_utils;
  auto* space       = get_shared_mem_space();
  auto const stream = cudf::get_default_stream();
  auto const mr     = space->get_default_allocator();
  std::vector<int32_t> keys{1, 1, 2, 3, 2, 1, 3};
  std::vector<std::string> strings{"a", "", "b", "cccc", "e", "f", "gg"};
  std::vector<int64_t> ids{0, 1, 2, 3, 4, 5, 6};
  auto key  = sirius::test::vector_to_cudf_column<gpu_type_traits<int32_t>>(keys, stream, mr);
  auto text = sirius::test::vector_to_cudf_column<gpu_type_traits<string_tag>>(strings, stream, mr);
  auto add_nulls = [&](cudf::column& column, cudf::bitmask_type bits) {
    auto mask = cudf::create_null_mask(column.size(), cudf::mask_state::ALL_VALID, stream, mr);
    REQUIRE(
      cudaMemcpyAsync(mask.data(), &bits, sizeof(bits), cudaMemcpyHostToDevice, stream.get()) ==
      cudaSuccess);
    stream.sync();
    column.set_null_mask(std::move(mask), 2);
  };
  add_nulls(*key, 0b1011011);
  add_nulls(*text, 0b1101101);
  auto const key_valid  = copy_validity_to_host(key->view());
  auto const text_valid = copy_validity_to_host(text->view());
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(key));
  columns.push_back(std::move(text));
  columns.push_back(sirius::test::vector_to_cudf_column<gpu_type_traits<int64_t>>(ids, stream, mr));
  auto batch =
    make_data_batch(std::make_unique<cudf::table>(std::move(columns)), *space, stream, {});
  auto ro          = batch->to_read_only();
  auto const input = get_cudf_table_view(ro);
  auto cast        = cudf::cast(input.column(0), cudf::data_type{cudf::type_id::INT64}, stream, mr);
  // More destinations than rows also exercises empty string/null-mask slices.
  constexpr int partitions = 16;
  auto reference           = cudf::hash_partition(
    cudf::table_view{{input.column(0), input.column(1), input.column(2), cast->view()}},
    {3, 1},
    partitions,
    cudf::hash_id::HASH_MURMUR3,
    cudf::DEFAULT_HASH_SEED,
    stream,
    mr);
  auto const reference_ids = copy_column_to_host<int64_t>(reference.first->view().column(2));
  auto outputs             = gpu_partition_impl::hash_partition(
    ro,
    {0, 1},
    {cudf::data_type{cudf::type_id::INT64}, cudf::data_type{cudf::type_id::EMPTY}},
    partitions,
    stream,
    *space);
  REQUIRE(outputs.size() == partitions);
  for (int p = 0; p < partitions; ++p) {
    auto const output = get_cudf_table_view(*outputs[p]);
    REQUIRE(output.num_columns() == 3);
    REQUIRE(output.column(0).type() == input.column(0).type());
    auto actual_ids        = copy_column_to_host<int64_t>(output.column(2));
    auto actual_keys       = copy_column_to_host<int32_t>(output.column(0));
    auto actual_text       = copy_column_to_host<std::string>(output.column(1));
    auto actual_key_valid  = copy_validity_to_host(output.column(0));
    auto actual_text_valid = copy_validity_to_host(output.column(1));
    for (std::size_t row = 0; row < actual_ids.size(); ++row) {
      auto const id = actual_ids[row];
      REQUIRE(id >= 0);
      REQUIRE(id < static_cast<int64_t>(ids.size()));
      CHECK(actual_key_valid[row] == key_valid[id]);
      CHECK(actual_text_valid[row] == text_valid[id]);
      if (key_valid[id]) { CHECK(actual_keys[row] == keys[id]); }
      if (text_valid[id]) { CHECK(actual_text[row] == strings[id]); }
    }
    auto const end = p + 1 == partitions ? ids.size() : reference.second[p + 1];
    std::vector<int64_t> expected(reference_ids.begin() + reference.second[p],
                                  reference_ids.begin() + end);
    std::sort(expected.begin(), expected.end());
    std::sort(actual_ids.begin(), actual_ids.end());
    CHECK(actual_ids == expected);
  }
  CHECK(copy_column_to_host<int32_t>(get_cudf_table_view(ro).column(0)) == keys);
  CHECK(copy_validity_to_host(get_cudf_table_view(ro).column(0)) == key_valid);
  CHECK(copy_validity_to_host(get_cudf_table_view(ro).column(1)) == text_valid);
}

namespace {

using sirius::test::vector_to_cudf_column;
using sirius::test::operator_utils::gpu_type_traits;

/// A batch of [key, row INT64] where key = row / 5, in ascending or descending row order.
template <typename Key = int64_t>
std::shared_ptr<data_batch> make_key_row_batch(int num_rows,
                                               bool descending,
                                               memory_space& mem_space)
{
  std::vector<Key> keys;
  std::vector<int64_t> rows;
  for (int i = 0; i < num_rows; ++i) {
    int const row = descending ? num_rows - 1 - i : i;
    keys.push_back(static_cast<Key>(row / 5));
    rows.push_back(row);
  }
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(vector_to_cudf_column<gpu_type_traits<Key>>(keys));
  columns.push_back(vector_to_cudf_column<gpu_type_traits<int64_t>>(rows));
  return sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                 mem_space,
                                 cudf::get_default_stream(),
                                 sirius::telemetry::batch_telemetry_info{});
}

/// Partitions @p batch by column 0 and returns, per partition, its rows as [key, row].
std::vector<std::vector<std::vector<int64_t>>> partition_by_key(data_batch& batch,
                                                                int num_partitions,
                                                                memory_space& mem_space,
                                                                bool preserve_input_order = false)
{
  std::vector<std::shared_ptr<data_batch>> output_batches;
  {
    auto ro        = batch.to_read_only();
    output_batches = gpu_partition_impl::hash_partition(
      ro, {0}, num_partitions, cudf::get_default_stream(), mem_space, {}, preserve_input_order);
  }
  validate_hash_partition(batch, output_batches, num_partitions);
  std::vector<std::vector<std::vector<int64_t>>> partitions(num_partitions);
  for (int partition_idx = 0; partition_idx < num_partitions; ++partition_idx) {
    copy_data_to_host_by_rows(sirius::get_cudf_table_view(*output_batches[partition_idx]),
                              partitions[partition_idx]);
  }
  return partitions;
}

}  // namespace

TEMPLATE_TEST_CASE("Hash partition keeps the order of a sorted key and places keys consistently",
                   "[operator][hash_partition]",
                   int32_t,
                   int64_t)
{
  auto* mem_space              = get_shared_mem_space();
  constexpr int num_input_rows = 500;
  constexpr int num_partitions = 4;

  // A sorted key with the planner's hint takes the order-preserving path: rows stay in input order
  // within a partition.
  auto sorted_batch =
    make_key_row_batch<TestType>(num_input_rows, /*descending=*/false, *mem_space);
  auto sorted = partition_by_key(*sorted_batch, num_partitions, *mem_space, true);
  std::map<int64_t, int> partition_of_key;
  for (int partition_idx = 0; partition_idx < num_partitions; ++partition_idx) {
    auto const& rows = sorted[partition_idx];
    for (std::size_t row_idx = 1; row_idx < rows.size(); ++row_idx) {
      REQUIRE(rows[row_idx - 1][1] < rows[row_idx][1]);
    }
    for (auto const& row : rows) {
      auto const [it, inserted] = partition_of_key.emplace(row[0], partition_idx);
      REQUIRE(it->second == partition_idx);
    }
  }

  // Without the hint, or with a descending key, the plain `cudf::hash_partition` path runs, but
  // each key must land in the same partition as in the order-preserving batch: batches of one
  // input may take different paths.
  auto unhinted = partition_by_key(*sorted_batch, num_partitions, *mem_space);
  for (int partition_idx = 0; partition_idx < num_partitions; ++partition_idx) {
    for (auto const& row : unhinted[partition_idx]) {
      REQUIRE(partition_of_key.at(row[0]) == partition_idx);
    }
  }
  auto descending_batch =
    make_key_row_batch<TestType>(num_input_rows, /*descending=*/true, *mem_space);
  auto descending = partition_by_key(*descending_batch, num_partitions, *mem_space);
  for (int partition_idx = 0; partition_idx < num_partitions; ++partition_idx) {
    for (auto const& row : descending[partition_idx]) {
      REQUIRE(partition_of_key.at(row[0]) == partition_idx);
    }
  }
}

TEST_CASE("Hash partition of a batch with no rows", "[operator][hash_partition]")
{
  auto* mem_space = get_shared_mem_space();
  auto empty      = make_key_row_batch(0, /*descending=*/false, *mem_space);
  auto partitions = partition_by_key(*empty, 3, *mem_space);
  REQUIRE(partitions.size() == 3);
  for (auto const& rows : partitions) {
    CHECK(rows.empty());
  }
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

TEST_CASE("Hash partition after a partitioning with the same seed leaves buckets empty",
          "[operator][hash_partition]")
{
  // An exchange routes rows to 2 workers; PARTITION then splits one worker's share into 4.
  auto* mem_space                                        = get_shared_mem_space();
  std::vector<cudf::data_type> column_types              = {cudf::data_type{cudf::type_id::INT64},
                                                            cudf::data_type{cudf::type_id::INT32}};
  std::vector<std::optional<std::pair<int, int>>> ranges = {
    std::optional<std::pair<int, int>>({0, 100000}), std::nullopt};
  auto input_batch = create_batch_with_random_data(4000, column_types, ranges, *mem_space);

  auto count_empty_buckets = [&](uint32_t exchange_seed) {
    std::shared_ptr<data_batch> worker_share;
    {
      auto ro      = input_batch->to_read_only();
      worker_share = gpu_partition_impl::hash_partition(
        ro, {0}, {}, 2, cudf::get_default_stream(), *mem_space, {}, exchange_seed)[0];
    }
    auto ro = worker_share->to_read_only();
    auto buckets =
      gpu_partition_impl::hash_partition(ro, {0}, 4, cudf::get_default_stream(), *mem_space);
    validate_hash_partition(*worker_share, buckets, 4);
    int empty = 0;
    for (auto const& bucket : buckets) {
      if (sirius::get_cudf_table_view(*bucket).num_rows() == 0) { ++empty; }
    }
    return empty;
  };

  // Same seed: a worker's rows all share one parity of hash % 2, and hash % 4 keeps that parity, so
  // 2 of the 4 buckets stay empty.
  CHECK(count_empty_buckets(cudf::DEFAULT_HASH_SEED) == 2);
  CHECK(count_empty_buckets(sirius::op::exchange_spec::default_hash_seed) == 0);
}
