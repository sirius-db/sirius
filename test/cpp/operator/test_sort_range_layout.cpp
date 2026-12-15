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

#include "operator_test_utils.hpp"
#include "sort_range_test_utils.hpp"

#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <catch.hpp>
#include <op/sort_range_layout.hpp>
#include <sirius/exception.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace sirius::test::operator_utils;
using namespace sirius::test::sort_range;

namespace {

duckdb::BoundOrderByNode order(duckdb::idx_t column,
                               duckdb::LogicalType type      = duckdb::LogicalType::INTEGER,
                               duckdb::OrderType direction   = duckdb::OrderType::ASCENDING,
                               duckdb::OrderByNullType nulls = duckdb::OrderByNullType::NULLS_LAST)
{
  return duckdb::BoundOrderByNode(
    direction, nulls, duckdb::make_uniq<duckdb::BoundReferenceExpression>(type, column));
}

duckdb::vector<duckdb::BoundOrderByNode> one_order(
  duckdb::LogicalType type      = duckdb::LogicalType::INTEGER,
  duckdb::OrderType direction   = duckdb::OrderType::ASCENDING,
  duckdb::OrderByNullType nulls = duckdb::OrderByNullType::NULLS_LAST)
{
  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(order(0, type, direction, nulls));
  return orders;
}

std::vector<std::shared_ptr<cucascade::data_batch>> int_batches(
  std::vector<std::vector<std::int32_t>> const& values)
{
  auto* space = get_default_gpu_space();
  std::vector<std::shared_ptr<cucascade::data_batch>> batches;
  for (auto const& batch : values) {
    batches.push_back(make_numeric_batch<std::int32_t>(*space, batch, cudf::type_id::INT32));
  }
  return batches;
}

bool precedes(key_row const& a,
              key_row const& b,
              duckdb::vector<duckdb::BoundOrderByNode> const& orders)
{
  for (std::size_t i = 0; i < orders.size(); ++i) {
    auto const& x = a[i];
    auto const& y = b[i];
    if (x == y) { continue; }
    bool const x_null = std::holds_alternative<std::monostate>(x);
    bool const y_null = std::holds_alternative<std::monostate>(y);
    if (x_null || y_null) {
      return x_null == (orders[i].null_order == duckdb::OrderByNullType::NULLS_FIRST);
    }
    bool const ascending = orders[i].type == duckdb::OrderType::ASCENDING;
    return ascending ? x < y : y < x;
  }
  return false;
}

void check_layout(layout const& result,
                  std::vector<std::shared_ptr<cucascade::data_batch>> const& batches,
                  duckdb::vector<duckdb::BoundOrderByNode> const& orders)
{
  CHECK(result.input_batches == batches.size());
  REQUIRE(result.counted.size() == result.published.size());
  REQUIRE(result.keys.size() == result.counted.size());
  std::size_t total_rows = 0;
  std::vector<key_row> output;
  for (std::size_t range = 0; range < result.counted.size(); ++range) {
    auto const& counted = result.counted[range];
    auto const& actual  = result.published[range];
    CHECK(counted.rows == actual.rows);
    CHECK(counted.bytes == actual.bytes);
    CHECK(counted.slices == actual.slices);
    total_rows += actual.rows;
    output.insert(output.end(), result.keys[range].begin(), result.keys[range].end());
  }
  std::vector<std::size_t> columns;
  for (auto const& node : orders) {
    columns.push_back(node.expression->Cast<duckdb::BoundReferenceExpression>().Index());
  }
  std::vector<key_row> input;
  for (auto const& batch : batches) {
    auto keys = read_keys(*batch, columns);
    input.insert(input.end(), keys.begin(), keys.end());
  }
  CHECK(total_rows == input.size());
  REQUIRE(output.size() == input.size());
  for (std::size_t i = 1; i < output.size(); ++i) {
    CHECK_FALSE(precedes(output[i], output[i - 1], orders));
  }
  std::map<key_row, std::size_t> in_counts, out_counts;
  for (auto const& row : input) {
    ++in_counts[row];
  }
  for (auto const& row : output) {
    ++out_counts[row];
  }
  CHECK(in_counts == out_counts);
}

layout run_checked(std::vector<std::shared_ptr<cucascade::data_batch>> const& batches,
                   duckdb::vector<duckdb::BoundOrderByNode> const& orders,
                   std::uint64_t sample_bytes,
                   std::uint64_t target_bytes,
                   layout_options options = {})
{
  std::size_t cardinality = 0;
  for (auto const& batch : batches) {
    cardinality += sirius::get_cudf_table_view(*batch).num_rows();
  }
  auto result = run_layout(batches, orders, sample_bytes, target_bytes, cardinality, options);
  check_layout(result, batches, orders);
  return result;
}

}  // namespace

TEST_CASE("Sort ranges preserve uniform random keys", "[sort_range_layout]")
{
  std::mt19937 rng(2579);
  std::vector<std::vector<std::int32_t>> values(4, std::vector<std::int32_t>(250));
  for (auto& batch : values) {
    for (auto& value : batch) {
      value = static_cast<std::int32_t>(rng() % 10000);
    }
    std::sort(batch.begin(), batch.end());
  }
  auto batches = int_batches(values);
  auto result  = run_checked(batches, one_order(), 100000, 80);
  CHECK(result.sample.num_ranges > 4);
}

TEST_CASE("Sort ranges count the single-range path", "[sort_range_layout]")
{
  auto batches = int_batches({{1, 2, 3}, {4, 5, 6}});
  auto result  = run_checked(batches, one_order(), 100000, 100000);
  REQUIRE(result.counted.size() == 1);
  CHECK(result.counted.front().rows == 6);
  CHECK(result.counted.front().slices == 2);
}

TEST_CASE("Sort ranges keep a heavy key together with splitting off", "[sort_range_layout]")
{
  std::vector<std::vector<std::int32_t>> values(4);
  for (auto& batch : values) {
    for (int i = 0; i < 150; ++i) {
      batch.push_back(i);
    }
    batch.insert(batch.end(), 100, 75);
    std::sort(batch.begin(), batch.end());
  }
  auto batches = int_batches(values);
  auto result  = run_checked(batches, one_order(), 100000, 80);
  REQUIRE(result.sample.repeated_boundaries.has_value());
  CHECK(*result.sample.repeated_boundaries > 0);
  auto empty = std::count_if(
    result.counted.begin(), result.counted.end(), [](auto const& r) { return r.rows == 0; });
  // The repeats are counted, then dropped: with splitting off they would only make empty ranges.
  // Only the first range can still be empty.
  CHECK(empty <= 1);
  auto ranges_with_key =
    std::count_if(result.keys.begin(), result.keys.end(), [](auto const& rows) {
      return std::any_of(rows.begin(), rows.end(), [](auto const& row) {
        return row[0] == key_cell{std::int64_t{75}};
      });
    });
  CHECK(ranges_with_key == 1);
}

TEST_CASE("Sort ranges with all equal keys use one range with splitting off", "[sort_range_layout]")
{
  auto batches =
    int_batches(std::vector<std::vector<std::int32_t>>(4, std::vector<std::int32_t>(250, 7)));
  auto result = run_checked(batches, one_order(), 100000, 80);
  CHECK(std::count_if(result.counted.begin(), result.counted.end(), [](auto const& r) {
          return r.rows > 0;
        }) == 1);
}

TEST_CASE("Sort ranges split a key covering forty percent of rows", "[sort_range_layout]")
{
  std::vector<std::vector<std::int32_t>> values(4);
  for (auto& batch : values) {
    for (int i = 0; i < 150; ++i) {
      batch.push_back(i);
    }
    batch.insert(batch.end(), 100, 75);
    std::sort(batch.begin(), batch.end());
  }
  auto result =
    run_checked(int_batches(values), one_order(), 100000, 80, {.split_equal_keys = true});
  REQUIRE(result.sample.num_ranges == 50);
  CHECK(result.sample.split_equal_keys);
  CHECK(result.sample.split_boundaries > 0);
  auto ranges_with_key =
    std::count_if(result.keys.begin(), result.keys.end(), [](auto const& rows) {
      return std::any_of(rows.begin(), rows.end(), [](auto const& row) {
        return row[0] == key_cell{std::int64_t{75}};
      });
    });
  CHECK(ranges_with_key > 1);
  for (auto const& range : result.counted) {
    // Four 250-row batches give a 20-row share; each batch can round by one row.
    CHECK(range.rows >= 16);
    CHECK(range.rows <= 24);
  }
}

TEST_CASE("Sort ranges spread all equal keys", "[sort_range_layout]")
{
  auto batches =
    int_batches(std::vector<std::vector<std::int32_t>>(4, std::vector<std::int32_t>(250, 7)));
  auto first  = run_checked(batches, one_order(), 100000, 80, {.split_equal_keys = true});
  auto second = run_checked(batches, one_order(), 100000, 80, {.split_equal_keys = true});
  REQUIRE(first.sample.num_ranges == 50);
  CHECK(first.sample.split_boundaries == 49);
  for (std::size_t i = 0; i < first.counted.size(); ++i) {
    // Each of the four batches can round the 20-row share by at most one.
    CHECK(first.counted[i].rows >= 16);
    CHECK(first.counted[i].rows <= 24);
    CHECK(first.counted[i].rows == second.counted[i].rows);
  }
}

TEST_CASE("Sort ranges preserve NULL-heavy orders", "[sort_range_layout]")
{
  auto* space = get_default_gpu_space();
  for (auto direction : {duckdb::OrderType::ASCENDING, duckdb::OrderType::DESCENDING}) {
    for (auto nulls : {duckdb::OrderByNullType::NULLS_FIRST, duckdb::OrderByNullType::NULLS_LAST}) {
      std::vector<std::int32_t> values(200);
      std::iota(values.begin(), values.end(), 0);
      if (direction == duckdb::OrderType::DESCENDING) {
        std::reverse(values.begin(), values.end());
      }
      std::vector<bool> valid(200, true);
      if (nulls == duckdb::OrderByNullType::NULLS_FIRST) {
        std::fill(valid.begin(), valid.begin() + 100, false);
      } else {
        std::fill(valid.begin() + 100, valid.end(), false);
      }
      auto batch =
        make_numeric_batch_with_nulls<std::int32_t>(*space, values, valid, cudf::type_id::INT32);
      auto orders = one_order(duckdb::LogicalType::INTEGER, direction, nulls);
      run_checked({batch}, orders, 100000, 80);
      auto split = run_checked({batch}, orders, 100000, 80, {.split_equal_keys = true});
      CHECK(split.sample.split_boundaries > 0);
      auto const share = 200 / split.sample.num_ranges;
      for (auto const& range : split.counted) {
        // One fully sampled batch gives each range either floor or ceil of its share.
        CHECK(range.rows >= share);
        CHECK(range.rows <= share + 1);
      }
    }
  }
}

TEST_CASE("Sort ranges preserve two keys", "[sort_range_layout]")
{
  bool const split_equal_keys = GENERATE(false, true);
  CAPTURE(split_equal_keys);
  auto* space = get_default_gpu_space();
  std::vector<std::int64_t> first(300, 5), second(300);
  std::iota(second.begin(), second.end(), 0);
  auto batch =
    make_two_column_batch<std::int64_t, std::int64_t>(*space, first, second, cudf::type_id::INT64);
  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(order(0, duckdb::LogicalType::BIGINT));
  orders.push_back(order(1, duckdb::LogicalType::BIGINT));
  auto split = run_checked({batch}, orders, 100000, 80, {.split_equal_keys = split_equal_keys});
  CHECK(split.sample.split_boundaries == 0);
  for (auto const& range : split.counted) {
    // Unique full keys divide 300 rows into 60 five-row ranges.
    CHECK(range.rows == 5);
  }
}

TEST_CASE("Sort ranges split a repeated pair of keys", "[sort_range_layout]")
{
  auto* space = get_default_gpu_space();
  std::vector<std::int64_t> first, second;
  for (int i = 0; i < 150; ++i) {
    first.push_back(i);
    second.push_back(0);
  }
  first.insert(first.end(), 100, 75);
  second.insert(second.end(), 100, 0);
  std::vector<std::pair<std::int64_t, std::int64_t>> pairs;
  for (std::size_t i = 0; i < first.size(); ++i) {
    pairs.emplace_back(first[i], second[i]);
  }
  std::sort(pairs.begin(), pairs.end());
  for (std::size_t i = 0; i < pairs.size(); ++i) {
    first[i]  = pairs[i].first;
    second[i] = pairs[i].second;
  }
  auto batch =
    make_two_column_batch<std::int64_t, std::int64_t>(*space, first, second, cudf::type_id::INT64);
  duckdb::vector<duckdb::BoundOrderByNode> orders;
  orders.push_back(order(0, duckdb::LogicalType::BIGINT));
  orders.push_back(order(1, duckdb::LogicalType::BIGINT));
  auto result = run_checked({batch}, orders, 100000, 160, {.split_equal_keys = true});
  CHECK(result.sample.split_boundaries > 0);
  CHECK(std::count_if(result.keys.begin(), result.keys.end(), [](auto const& rows) {
          return std::any_of(rows.begin(), rows.end(), [](auto const& row) {
            return row[0] == key_cell{std::int64_t{75}} && row[1] == key_cell{std::int64_t{0}};
          });
        }) > 1);
}

TEST_CASE("Sort ranges spread one-row equal-key batches", "[sort_range_layout]")
{
  std::vector<std::vector<std::int32_t>> values(2000, std::vector<std::int32_t>{7});
  auto result =
    run_checked(int_batches(values), one_order(), 100000, 1000, {.split_equal_keys = true});
  REQUIRE(result.sample.num_ranges == 8);
  for (auto const& range : result.counted) {
    // 250 expected rows with a standard deviation near 15. Batch IDs vary with test order, so
    // the bounds allow five deviations.
    CHECK(range.rows >= 175);
    CHECK(range.rows <= 325);
  }
}

TEST_CASE("Sort ranges preserve string keys", "[sort_range_layout]")
{
  bool const split_equal_keys = GENERATE(false, true);
  bool const repeated_keys    = GENERATE(false, true);
  CAPTURE(split_equal_keys, repeated_keys);
  auto* space = get_default_gpu_space();
  std::vector<std::string> values;
  for (int i = 0; i < 300; ++i) {
    values.push_back("key-" + std::to_string(1000 + (repeated_keys ? i / 100 : i)));
  }
  auto batch  = make_string_batch(*space, values);
  auto result = run_checked({batch},
                            one_order(duckdb::LogicalType::VARCHAR),
                            100000,
                            120,
                            {.split_equal_keys = split_equal_keys});
  if (repeated_keys) {
    auto nonempty = std::count_if(
      result.counted.begin(), result.counted.end(), [](auto const& r) { return r.rows > 0; });
    if (split_equal_keys) {
      CHECK(result.sample.split_boundaries > 0);
      CHECK(nonempty > 3);
    } else {
      CHECK(result.sample.split_boundaries == 0);
      CHECK(nonempty == 3);
    }
  } else {
    CHECK(result.sample.split_boundaries == 0);
  }
}

TEST_CASE("Sort ranges count wide-row bytes", "[sort_range_layout]")
{
  auto* space = get_default_gpu_space();
  std::vector<std::int64_t> keys(300);
  std::iota(keys.begin(), keys.end(), 0);
  std::vector<std::string> payload;
  for (auto key : keys) {
    payload.emplace_back(10 + key, 'x');
  }
  auto batch =
    make_two_column_batch<std::int64_t, std::string>(*space, keys, payload, cudf::type_id::STRING);
  auto result      = run_checked({batch}, one_order(duckdb::LogicalType::BIGINT), 1000000, 1000);
  auto minmax_rows = std::minmax_element(
    result.counted.begin(), result.counted.end(), [](auto const& a, auto const& b) {
      return a.rows < b.rows;
    });
  auto minmax_bytes = std::minmax_element(
    result.counted.begin(), result.counted.end(), [](auto const& a, auto const& b) {
      return a.bytes < b.bytes;
    });
  INFO("wide rows: rows min=" << minmax_rows.first->rows << " max=" << minmax_rows.second->rows
                              << ", bytes min=" << minmax_bytes.first->bytes
                              << " max=" << minmax_bytes.second->bytes);
  CHECK(minmax_bytes.second->bytes > minmax_bytes.first->bytes);
  CHECK(result.sample.complete_input);
}

TEST_CASE("Sort ranges cluster later batches in last range when chosen after one batch",
          "[sort_range_layout]")
{
  bool const split_equal_keys = GENERATE(false, true);
  CAPTURE(split_equal_keys);
  std::vector<std::vector<std::int32_t>> values(4, std::vector<std::int32_t>(100));
  for (int b = 0; b < 4; ++b) {
    std::iota(values[b].begin(), values[b].end(), b * 100);
  }
  auto batches = int_batches(values);
  auto bytes   = batches.front()->to_read_only().get_data()->get_size_in_bytes();
  auto result  = run_checked(batches,
                            one_order(),
                            bytes,
                            50,
                             {.upstream_finished = false, .split_equal_keys = split_equal_keys});
  CHECK(result.sample.sample_batches == 1);
  CHECK(result.counted.back().rows >= 300);
  for (std::size_t range = 0; range + 1 < result.keys.size(); ++range) {
    for (auto const& row : result.keys[range]) {
      CHECK(std::get<std::int64_t>(row[0]) < 100);
    }
  }
}

TEST_CASE("Sort ranges cluster reversed arrival in first range when chosen after one batch",
          "[sort_range_layout]")
{
  bool const split_equal_keys = GENERATE(false, true);
  CAPTURE(split_equal_keys);
  std::vector<std::vector<std::int32_t>> values(4, std::vector<std::int32_t>(100));
  for (int b = 0; b < 4; ++b) {
    std::iota(values[b].begin(), values[b].end(), b * 100);
  }
  std::reverse(values.begin(), values.end());
  auto batches = int_batches(values);
  auto bytes   = batches.front()->to_read_only().get_data()->get_size_in_bytes();
  auto result  = run_checked(batches,
                            one_order(),
                            bytes,
                            50,
                             {.upstream_finished = false, .split_equal_keys = split_equal_keys});
  CHECK(result.sample.sample_batches == 1);
  CHECK(result.counted.front().rows >= 300);
  for (std::size_t range = 1; range < result.keys.size(); ++range) {
    for (auto const& row : result.keys[range]) {
      CHECK(std::get<std::int64_t>(row[0]) >= 300);
    }
  }
}

TEST_CASE("Sort ranges balance batches that arrive in key order when chosen after all input",
          "[sort_range_layout]")
{
  std::vector<std::vector<std::int32_t>> values(4, std::vector<std::int32_t>(100));
  for (int b = 0; b < 4; ++b) {
    std::iota(values[b].begin(), values[b].end(), b * 100);
  }
  bool const reversed = GENERATE(false, true);
  if (reversed) { std::reverse(values.begin(), values.end()); }
  auto result = run_checked(int_batches(values), one_order(), 100000, 50);
  CHECK(result.sample.complete_input);
  CHECK(result.sample.sample_batches == 4);
  REQUIRE(result.sample.num_ranges == 32);
  for (auto const& range : result.counted) {
    // 400 distinct keys in 32 ranges.
    CHECK(range.rows >= 12);
    CHECK(range.rows <= 13);
  }
}

TEST_CASE("Sort ranges balance key-row samples with a stride above one", "[sort_range_layout]")
{
  bool const split_equal_keys = GENERATE(false, true);
  CAPTURE(split_equal_keys);
  std::mt19937 rng(2579);
  std::uniform_int_distribution<std::int32_t> key(0, 1000000);
  std::vector<std::vector<std::int32_t>> values(3, std::vector<std::int32_t>(20000));
  for (auto& batch : values) {
    for (auto& value : batch) {
      value = key(rng);
    }
    std::sort(batch.begin(), batch.end());
  }
  auto result = run_checked(int_batches(values),
                            one_order(),
                            1000000,
                            30000,
                            {.split_equal_keys = split_equal_keys, .max_sample_key_rows = 4096});
  REQUIRE(result.sample.sample_stride > 1);
  REQUIRE(result.sample.num_ranges == 8);
  for (auto const& range : result.counted) {
    CHECK(std::abs(static_cast<double>(range.rows) / 7500.0 - 1.0) <= 0.05);
  }
}

TEST_CASE("Sort ranges weight unequal batches by their row counts", "[sort_range_layout]")
{
  bool const split_equal_keys = GENERATE(false, true);
  CAPTURE(split_equal_keys);
  std::mt19937 rng(2580);
  std::uniform_int_distribution<std::int32_t> wide(0, 1000000);
  std::uniform_int_distribution<std::int32_t> narrow(450000, 550000);
  std::vector<std::vector<std::int32_t>> values(2);
  values[0].resize(40000);
  values[1].resize(4000);
  for (auto& value : values[0]) {
    value = wide(rng);
  }
  for (auto& value : values[1]) {
    value = narrow(rng);
  }
  for (auto& batch : values) {
    std::sort(batch.begin(), batch.end());
  }
  auto result = run_checked(int_batches(values),
                            one_order(),
                            1000000,
                            22000,
                            {.split_equal_keys = split_equal_keys, .max_sample_key_rows = 4096});
  REQUIRE(result.sample.sample_stride > 1);
  REQUIRE(result.sample.num_ranges == 8);
  for (auto const& range : result.counted) {
    CHECK(std::abs(static_cast<double>(range.rows) / 5500.0 - 1.0) <= 0.05);
  }
}

TEST_CASE("Sort ranges are no more than the sampled key rows", "[sort_range_layout]")
{
  bool const split_equal_keys = GENERATE(false, true);
  CAPTURE(split_equal_keys);
  std::vector<std::int32_t> keys(4096);
  std::iota(keys.begin(), keys.end(), 0);
  // The byte target asks for many more ranges than the 16 key rows kept.
  auto result = run_checked(int_batches({keys}),
                            one_order(),
                            1000000,
                            64,
                            {.split_equal_keys = split_equal_keys, .max_sample_key_rows = 16});
  REQUIRE(result.sample.sample_key_rows == 16);
  CHECK(result.sample.num_ranges == 16);
  REQUIRE(result.sample.repeated_boundaries.has_value());
  CHECK(*result.sample.repeated_boundaries == 0);
  REQUIRE(result.counted.size() == 16);
  for (auto const& range : result.counted) {
    CHECK(range.rows > 0);
  }
}

TEST_CASE("Sort ranges retain rows in a batch shorter than the key-row stride",
          "[sort_range_layout]")
{
  bool const split_equal_keys = GENERATE(false, true);
  CAPTURE(split_equal_keys);
  std::vector<std::int32_t> large(40000);
  std::iota(large.begin(), large.end(), 0);
  auto result = run_checked(int_batches({large, {10, 11, 12}}),
                            one_order(),
                            1000000,
                            20000,
                            {.split_equal_keys = split_equal_keys, .max_sample_key_rows = 4096});
  // The first key row of a batch is past its third row at this stride: the short batch gives
  // its one row, the large one every 16th.
  REQUIRE(result.sample.sample_stride == 16);
  CHECK(result.sample.sample_key_rows == 2501);
}

TEST_CASE("Sort ranges split equal keys from a thinned complete or partial sample",
          "[sort_range_layout]")
{
  bool const partial_sample   = GENERATE(false, true);
  bool const split_equal_keys = GENERATE(false, true);
  CAPTURE(partial_sample, split_equal_keys);
  // Unequal batches include one shorter than the sampling stride. With partial sampling, only
  // the first batch supplies boundaries, which must also split the later batches correctly.
  auto batches =
    int_batches({std::vector<std::int32_t>(2048, 7), std::vector<std::int32_t>(512, 7), {7}});
  auto const sample_bytes =
    partial_sample ? batches.front()->to_read_only().get_data()->get_size_in_bytes() : 0;
  auto result = run_checked(batches,
                            one_order(),
                            sample_bytes,
                            512,
                            {.upstream_finished   = !partial_sample,
                             .split_equal_keys    = split_equal_keys,
                             .max_sample_key_rows = 128});
  CHECK(result.sample.complete_input == !partial_sample);
  CHECK(result.sample.sample_batches == (partial_sample ? 1 : batches.size()));
  REQUIRE(result.sample.sample_stride > 1);
  REQUIRE(result.sample.sample_key_rows <= 128);
  REQUIRE(result.sample.num_ranges > 1);
  if (split_equal_keys) {
    CHECK(result.sample.split_boundaries > 0);
    auto const average_ceiling = (2561 + result.sample.num_ranges - 1) / result.sample.num_ranges;
    for (auto const& range : result.counted) {
      CHECK(range.rows > 0);
      // Leave room for sample quantiles and per-batch rounding, while rejecting concentration
      // of the heavy key in a single range. check_layout also verifies every row and key order.
      CHECK(range.rows <= 2 * average_ceiling);
    }
  } else {
    CHECK(result.sample.split_boundaries == 0);
    CHECK(std::count_if(result.counted.begin(), result.counted.end(), [](auto const& r) {
            return r.rows > 0;
          }) == 1);
  }
}

TEST_CASE("Sort sample hands its partitions to its layout", "[sort_range_layout]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const stream = cudf::get_default_stream();

  constexpr std::size_t rows_per_batch = 50;
  std::vector<std::int32_t> high_keys(rows_per_batch);
  std::iota(high_keys.begin(), high_keys.end(), 50);
  std::vector<std::int32_t> low_keys(rows_per_batch);
  std::iota(low_keys.begin(), low_keys.end(), 0);
  auto batch_high = make_numeric_batch<std::int32_t>(*space, high_keys, cudf::type_id::INT32);
  auto batch_low  = make_numeric_batch<std::int32_t>(*space, low_keys, cudf::type_id::INT32);

  // Two partitions: 1000 estimated rows of the sampled width exceed 2500 bytes per partition.
  sirius::op::sirius_physical_sort_sample sample(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    one_order(),
    1000,
    sirius::op::split_equal_keys::no,
    1'000'000,
    2500);
  auto const range_layout = sample.range_layout();
  REQUIRE(range_layout != nullptr);
  CHECK_FALSE(range_layout->ready());
  CHECK(range_layout->num_partitions() == 1);

  keep_key_rows(sample, {batch_high, batch_low}, stream);
  (void)sample.execute(sirius::op::pipelineable_operator_data({batch_high, batch_low}), stream);

  REQUIRE(range_layout->ready());
  CHECK(range_layout->num_partitions() == 2);
  CHECK(range_layout->sample_stats().num_ranges == 2);
  REQUIRE(range_layout->partition_boundaries() != nullptr);
  CHECK(copy_column_to_host<std::int32_t>(range_layout->partition_boundaries()->view().column(0)) ==
        std::vector<std::int32_t>{50});
  // The operator's accessors read the layout.
  CHECK(&sample.get_partition_boundaries() == range_layout->partition_boundaries());
  CHECK(sample.get_num_partitions() == 2);
}

TEST_CASE("Sort partition cuts by a layout set without a sample operator", "[sort_range_layout]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const stream = cudf::get_default_stream();

  auto range_layout = std::make_shared<sirius::op::sort_range_layout>();
  sirius::op::sirius_physical_sort_partition partition(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    one_order(),
    {},
    30);
  partition.set_range_layout(range_layout);

  std::vector<std::int32_t> keys(30);
  std::iota(keys.begin(), keys.end(), 0);
  auto const batch = make_numeric_batch<std::int32_t>(*space, keys, cudf::type_id::INT32);

  // Until the layout is ready the batch stays whole.
  {
    auto out          = partition.execute(sirius::op::pipelineable_operator_data({batch}), stream);
    auto const& whole = dynamic_cast<sirius::op::sort_partition_output const&>(*out);
    CHECK(whole.partitions == std::vector<std::size_t>{0});
    CHECK(whole.get_data_batches().size() == 1);
  }

  // Boundaries 10 and 20: a row equal to a boundary starts the next partition.
  auto const boundary_rows =
    make_numeric_batch<std::int32_t>(*space, {10, 20}, cudf::type_id::INT32);
  sirius::op::sort_range_layout::stats chosen;
  chosen.num_ranges = 3;
  range_layout->set_partitions(
    3,
    std::make_unique<cudf::table>(
      sirius::get_cudf_table_view(*boundary_rows), stream, space->get_default_allocator()),
    {},
    chosen);
  REQUIRE(range_layout->ready());
  CHECK_THROWS_AS(range_layout->set_partitions(1, nullptr, {}, chosen), std::logic_error);

  auto out        = partition.execute(sirius::op::pipelineable_operator_data({batch}), stream);
  auto const& cut = dynamic_cast<sirius::op::sort_partition_output const&>(*out);
  REQUIRE(cut.partitions == std::vector<std::size_t>{0, 1, 2});
  auto const& slices = cut.get_data_batches();
  REQUIRE(slices.size() == 3);
  for (std::size_t i = 0; i < slices.size(); ++i) {
    std::vector<std::int32_t> expected(10);
    std::iota(expected.begin(), expected.end(), static_cast<std::int32_t>(10 * i));
    CHECK(copy_column_to_host<std::int32_t>(sirius::get_cudf_table_view(*slices[i]).column(0)) ==
          expected);
  }

  // The operator frees the boundary rows when its pipeline ends.
  REQUIRE(range_layout->partition_boundaries() != nullptr);
  partition.finalize_operator();
  CHECK(range_layout->partition_boundaries() == nullptr);
}

TEST_CASE("Sort partition rejects a batch that precedes a cross-worker layout",
          "[sort_range_layout]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const stream = cudf::get_default_stream();

  // The layout of a sort across workers, marked by hand: no sample operator.
  auto range_layout = std::make_shared<sirius::op::sort_range_layout>();
  range_layout->set_cross_worker(true);
  sirius::op::sirius_physical_sort_partition partition(
    sirius::from_duckdb_vec(duckdb::vector<duckdb::LogicalType>{duckdb::LogicalType::INTEGER}),
    one_order(),
    {},
    3);
  partition.set_range_layout(range_layout);
  auto const batch = make_numeric_batch<std::int32_t>(*space, {1, 2, 3}, cudf::type_id::INT32);

  // The range exchange's source holds every batch until the layout is ready, so one that gets
  // here earlier is an error. A task with no batch is not.
  CHECK_THROWS_AS(partition.execute(sirius::op::pipelineable_operator_data({batch}), stream),
                  sirius::internal_exception);
  {
    auto out          = partition.execute(sirius::op::pipelineable_operator_data(), stream);
    auto const& empty = dynamic_cast<sirius::op::sort_partition_output const&>(*out);
    CHECK(empty.partitions.empty());
    CHECK(empty.get_data_batches().empty());
  }

  // Once the layout is ready, here with one partition, the batch passes.
  range_layout->set_partitions(1, nullptr, {}, sirius::op::sort_range_layout::stats{});
  auto out          = partition.execute(sirius::op::pipelineable_operator_data({batch}), stream);
  auto const& whole = dynamic_cast<sirius::op::sort_partition_output const&>(*out);
  CHECK(whole.partitions == std::vector<std::size_t>{0});
  CHECK(whole.get_data_batches().size() == 1);
}
