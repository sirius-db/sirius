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

#include <cudf/utilities/default_stream.hpp>

#include <rmm/cuda_stream.hpp>

#include <catch.hpp>
#include <data/data_batch_utils.hpp>
#include <op/sort_key_sample.hpp>

#include <algorithm>
#include <exception>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

using namespace sirius::op;
using namespace sirius::test::operator_utils;

namespace {

struct run {
  std::int32_t first;
  std::size_t rows;
};

std::shared_ptr<cucascade::data_batch> sorted_batch(cucascade::memory::memory_space& space,
                                                    run const& values)
{
  std::vector<std::int32_t> column(values.rows);
  std::iota(column.begin(), column.end(), values.first);
  return make_numeric_batch<std::int32_t>(space, column, cudf::type_id::INT32);
}

void add(sort_key_sample& sample,
         cucascade::data_batch& batch,
         cucascade::memory::memory_space& space,
         ::cuda::stream_ref stream = cudf::get_default_stream())
{
  sample.add(batch.get_batch_id(),
             sirius::get_cudf_table_view(batch),
             batch.to_read_only().get_data()->get_size_in_bytes(),
             space,
             stream);
}

std::vector<std::int32_t> kept(sort_key_sample const& sample,
                               cucascade::memory::memory_space& space)
{
  auto const keys = sample.on_device(space, cudf::get_default_stream());
  std::vector<std::int32_t> values;
  for (auto const& table : keys.tables) {
    auto const part = copy_column_to_host<std::int32_t>(table.column(0));
    values.insert(values.end(), part.begin(), part.end());
  }
  CHECK(values.size() == keys.key_rows);
  std::sort(values.begin(), values.end());
  return values;
}

//! The smallest stride whose rows fit @p max_key_rows, or at which every batch keeps one row.
std::size_t smallest_stride(std::vector<run> const& runs, std::size_t max_key_rows)
{
  std::size_t stride = 1;
  auto const total   = [&] {
    std::size_t rows = 0;
    for (auto const& r : runs) {
      rows += sort_key_sample::key_row_count(r.rows, stride);
    }
    return rows;
  };
  auto const batches = static_cast<std::size_t>(
    std::count_if(runs.begin(), runs.end(), [](run const& r) { return r.rows != 0; }));
  while (total() > max_key_rows && total() > batches) {
    stride *= 2;
  }
  return stride;
}

std::vector<std::int32_t> rows_at(std::vector<run> const& runs, std::size_t stride)
{
  std::vector<std::int32_t> values;
  for (auto const& r : runs) {
    for (auto row = sort_key_sample::first_kept_row(r.rows, stride); row < r.rows; row += stride) {
      values.push_back(r.first + static_cast<std::int32_t>(row));
    }
  }
  std::sort(values.begin(), values.end());
  return values;
}

//! @p value as a key of @p key_bytes bytes that sorts as the number does.
std::string long_key(std::int32_t value, std::size_t key_bytes)
{
  auto const digits = std::to_string(value);
  return std::string(key_bytes - digits.size(), '0') + digits;
}

std::shared_ptr<cucascade::data_batch> sorted_long_key_batch(cucascade::memory::memory_space& space,
                                                             run const& values,
                                                             std::size_t key_bytes)
{
  std::vector<std::string> column;
  column.reserve(values.rows);
  for (std::size_t row = 0; row < values.rows; ++row) {
    column.push_back(long_key(values.first + static_cast<std::int32_t>(row), key_bytes));
  }
  return make_string_batch(space, column);
}

std::vector<std::string> kept_long_keys(sort_key_sample const& sample,
                                        cucascade::memory::memory_space& space)
{
  auto const keys = sample.on_device(space, cudf::get_default_stream());
  std::vector<std::string> values;
  for (auto const& table : keys.tables) {
    auto const part = copy_column_to_host<std::string>(table.column(0));
    values.insert(values.end(), part.begin(), part.end());
  }
  std::sort(values.begin(), values.end());
  return values;
}

}  // namespace

TEST_CASE("Sort key rows kept at a stride are among those kept at smaller strides",
          "[sort_key_sample]")
{
  for (std::size_t stride = 1; stride <= 4096; stride *= 2) {
    auto const first = sort_key_sample::first_row(stride);
    CHECK(first < stride);
    CHECK(sort_key_sample::first_row(stride * 2) % stride == first);
    CHECK(sort_key_sample::key_row_count(0, stride) == 0);
    CHECK(sort_key_sample::key_row_count(first + 1, stride) == 1);
    CHECK(sort_key_sample::first_kept_row(first + 1, stride) == first);
    CHECK(sort_key_sample::key_row_count(first + stride, stride) == 1);
    CHECK(sort_key_sample::key_row_count(first + stride + 1, stride) == 2);
  }
  CHECK_THROWS_AS(sort_key_sample(0), std::invalid_argument);
  CHECK_THROWS_AS(sort_key_sample(1024, 0), std::invalid_argument);
}

TEST_CASE("A batch shorter than the stride keeps one row, among those of every smaller stride",
          "[sort_key_sample]")
{
  for (auto const rows : std::vector<std::size_t>{1, 2, 3, 5, 6, 21, 22, 100}) {
    for (std::size_t stride = 1; stride <= 4096; stride *= 2) {
      auto const row = sort_key_sample::first_kept_row(rows, stride);
      CHECK(row < rows);
      CHECK(sort_key_sample::key_row_count(rows, stride) >= 1);
      if (rows <= sort_key_sample::first_row(stride)) {
        CHECK(sort_key_sample::key_row_count(rows, stride) == 1);
      }
      if (stride > 1) {
        auto const below = sort_key_sample::first_kept_row(rows, stride / 2);
        CHECK(row >= below);
        CHECK((row - below) % (stride / 2) == 0);
      }
    }
  }
}

TEST_CASE("Sort key sample keeps every key row of a small input", "[sort_key_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  std::vector<run> const runs{{0, 100}, {100, 50}};

  sort_key_sample sample(1024);
  std::size_t bytes = 0;
  for (auto const& r : runs) {
    auto batch = sorted_batch(*space, r);
    bytes += batch->to_read_only().get_data()->get_size_in_bytes();
    add(sample, *batch, *space);
  }
  CHECK(sample.stride() == 1);
  CHECK(sample.seen().batches == 2);
  CHECK(sample.seen().rows == 150);
  CHECK(sample.seen().bytes == bytes);
  CHECK(kept(sample, *space) == rows_at(runs, 1));
}

TEST_CASE("Sort key sample doubles the stride until the kept rows fit, whatever the order",
          "[sort_key_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  constexpr std::size_t max_key_rows = 256;
  std::vector<run> const runs{{0, 1000}, {10000, 300}, {20000, 2500}, {30000, 3}};
  auto const stride = smallest_stride(runs, max_key_rows);
  REQUIRE(stride > 1);

  std::vector<std::shared_ptr<cucascade::data_batch>> batches;
  for (auto const& r : runs) {
    batches.push_back(sorted_batch(*space, r));
  }
  sort_key_sample forward(max_key_rows);
  for (auto const& batch : batches) {
    add(forward, *batch, *space);
  }
  sort_key_sample backward(max_key_rows);
  for (auto it = batches.rbegin(); it != batches.rend(); ++it) {
    add(backward, **it, *space);
  }

  auto const expected = rows_at(runs, stride);
  CHECK(expected.size() <= max_key_rows);
  CHECK(forward.stride() == stride);
  CHECK(backward.stride() == stride);
  CHECK(kept(forward, *space) == expected);
  CHECK(kept(backward, *space) == expected);
  CHECK(forward.on_device(*space, cudf::get_default_stream()).stride == stride);
}

TEST_CASE("Sort key sample holds at most its cap of key rows in host memory", "[sort_key_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  constexpr std::size_t max_key_rows = 64;
  std::vector<run> runs;
  for (std::int32_t i = 0; i < 16; ++i) {
    runs.push_back({i * 10000, 1024});
  }

  // The first batches are taken at smaller strides than the final one.
  sort_key_sample sample(max_key_rows);
  for (auto const& r : runs) {
    auto batch = sorted_batch(*space, r);
    add(sample, *batch, *space);
    CHECK(sample.host_key_rows() <= max_key_rows);
  }

  auto const stride = smallest_stride(runs, max_key_rows);
  REQUIRE(stride > 16);
  CHECK(sample.stride() == stride);
  CHECK(kept(sample, *space) == rows_at(runs, stride));
}

TEST_CASE("Sort key sample thins long keys until their bytes fit, whatever the order",
          "[sort_key_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  constexpr std::size_t max_key_rows  = 1024;
  constexpr std::size_t key_bytes     = 1024;
  constexpr std::size_t max_key_bytes = 64 * key_bytes;
  constexpr std::size_t stride        = 16;
  std::vector<run> const runs{{0, 200}, {1000, 60}, {2000, 500}};
  // The row cap keeps every row. The keys of half the stride do not fit the bytes.
  REQUIRE(smallest_stride(runs, max_key_rows) == 1);
  REQUIRE(rows_at(runs, stride / 2).size() * key_bytes > max_key_bytes);
  REQUIRE(rows_at(runs, stride).size() * key_bytes < max_key_bytes);

  std::vector<std::shared_ptr<cucascade::data_batch>> batches;
  for (auto const& r : runs) {
    batches.push_back(sorted_long_key_batch(*space, r, key_bytes));
  }
  sort_key_sample forward(max_key_rows, max_key_bytes);
  for (auto const& batch : batches) {
    add(forward, *batch, *space);
    CHECK(forward.host_key_bytes() <= max_key_bytes);
  }
  sort_key_sample backward(max_key_rows, max_key_bytes);
  for (auto it = batches.rbegin(); it != batches.rend(); ++it) {
    add(backward, **it, *space);
    CHECK(backward.host_key_bytes() <= max_key_bytes);
  }

  std::vector<std::string> expected;
  for (auto const value : rows_at(runs, stride)) {
    expected.push_back(long_key(value, key_bytes));
  }
  CHECK(forward.stride() == stride);
  CHECK(backward.stride() == stride);
  CHECK(forward.pieces_thinned_on_host() > 0);
  CHECK(backward.pieces_thinned_on_host() > 0);
  CHECK(kept_long_keys(forward, *space) == expected);
  CHECK(kept_long_keys(backward, *space) == expected);
}

TEST_CASE("Sort key sample thins keys with nulls in host memory", "[sort_key_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const stream                  = cudf::get_default_stream();
  auto const mr                      = get_resource_ref(*space);
  constexpr std::size_t max_key_rows = 64;
  std::vector<run> const runs{{0, 200}, {1000, 60}, {2000, 500}};
  auto const stride = smallest_stride(runs, max_key_rows);
  REQUIRE(stride > 4);

  // An INT32 key and a string key. Some rows are null in one, some in the other, and some
  // strings are empty.
  auto const number = [](run const& r, std::size_t row) {
    return r.first + static_cast<std::int32_t>(row);
  };
  auto const text = [&](run const& r, std::size_t row) {
    return row % 5 == 0 ? std::string{} : "key-" + std::to_string(number(r, row));
  };
  auto const number_valid = [](std::size_t row) { return row % 3 != 0; };
  auto const text_valid   = [](std::size_t row) { return row % 7 != 0; };

  sort_key_sample sample(max_key_rows);
  for (auto const& r : runs) {
    std::vector<std::int32_t> numbers(r.rows);
    std::vector<std::string> texts(r.rows);
    std::vector<bool> numbers_valid(r.rows);
    std::vector<bool> texts_valid(r.rows);
    for (std::size_t row = 0; row < r.rows; ++row) {
      numbers[row]       = number(r, row);
      texts[row]         = text(r, row);
      numbers_valid[row] = number_valid(row);
      texts_valid[row]   = text_valid(row);
    }
    auto const number_batch = make_numeric_batch_with_nulls<std::int32_t>(
      *space, numbers, numbers_valid, cudf::type_id::INT32);
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(std::make_unique<cudf::column>(
      sirius::get_cudf_table_view(*number_batch).column(0), stream, mr));
    columns.push_back(with_nulls(make_string_column(texts, stream, mr), texts_valid, stream, mr));
    auto const batch = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                               *space,
                                               stream,
                                               sirius::telemetry::batch_telemetry_info{});
    add(sample, *batch, *space);
  }
  REQUIRE(sample.stride() == stride);
  // The first batch was taken at a smaller stride and thinned as the others arrived.
  CHECK(sample.pieces_thinned_on_host() > 0);

  // One table a batch, in the order the batches were made.
  auto const keys = sample.on_device(*space, stream);
  REQUIRE(keys.tables.size() == runs.size());
  for (std::size_t position = 0; position < runs.size(); ++position) {
    auto const& r     = runs[position];
    auto const& table = keys.tables[position];
    REQUIRE(table.num_columns() == 2);
    auto const numbers       = copy_column_to_host<std::int32_t>(table.column(0));
    auto const numbers_valid = copy_validity_to_host(table.column(0));
    auto const texts         = copy_column_to_host<std::string>(table.column(1));
    auto const texts_valid   = copy_validity_to_host(table.column(1));
    std::size_t kept_row     = 0;
    for (auto row = sort_key_sample::first_kept_row(r.rows, stride); row < r.rows; row += stride) {
      REQUIRE(kept_row < numbers.size());
      CHECK(numbers_valid[kept_row] == number_valid(row));
      CHECK(texts_valid[kept_row] == text_valid(row));
      if (number_valid(row)) { CHECK(numbers[kept_row] == number(r, row)); }
      if (text_valid(row)) { CHECK(texts[kept_row] == text(r, row)); }
      ++kept_row;
    }
    CHECK(kept_row == numbers.size());
    CHECK(kept_row == texts.size());
    CHECK(static_cast<std::size_t>(table.column(0).null_count()) ==
          static_cast<std::size_t>(std::count(numbers_valid.begin(), numbers_valid.end(), false)));
    CHECK(static_cast<std::size_t>(table.column(1).null_count()) ==
          static_cast<std::size_t>(std::count(texts_valid.begin(), texts_valid.end(), false)));
  }
}

TEST_CASE("Sort key sample keeps a row of every batch shorter than the stride, whatever the order",
          "[sort_key_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  constexpr std::size_t max_key_rows = 16;
  std::vector<run> const runs{{0, 1000}, {5000, 1}, {6000, 3}, {7000, 1}, {9000, 2}};
  auto const stride = smallest_stride(runs, max_key_rows);
  // None of the short batches reaches the first row of the stride.
  REQUIRE(sort_key_sample::first_row(stride) >= 3);

  std::vector<std::shared_ptr<cucascade::data_batch>> batches;
  for (auto const& r : runs) {
    batches.push_back(sorted_batch(*space, r));
  }
  sort_key_sample forward(max_key_rows);
  for (auto const& batch : batches) {
    add(forward, *batch, *space);
  }
  sort_key_sample backward(max_key_rows);
  for (auto it = batches.rbegin(); it != batches.rend(); ++it) {
    add(backward, **it, *space);
  }

  auto const expected = rows_at(runs, stride);
  CHECK(expected.size() <= max_key_rows);
  for (std::int32_t const value : {5000, 6001, 7000, 9001}) {
    CHECK(std::count(expected.begin(), expected.end(), value) == 1);
  }
  CHECK(forward.stride() == stride);
  CHECK(backward.stride() == stride);
  CHECK(kept(forward, *space) == expected);
  CHECK(kept(backward, *space) == expected);
}

TEST_CASE("Sort key sample gives the rows of the batch each table of key rows stands for",
          "[sort_key_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  constexpr std::size_t max_key_rows = 16;
  // Two batches shorter than the stride among two longer ones.
  std::vector<run> const runs{{0, 1000}, {5000, 1}, {6000, 3}, {9000, 200}};
  sort_key_sample sample(max_key_rows);
  for (auto const& r : runs) {
    auto batch = sorted_batch(*space, r);
    add(sample, *batch, *space);
  }

  auto const keys = sample.on_device(*space, cudf::get_default_stream());
  REQUIRE(keys.stride > 1);
  REQUIRE(keys.tables.size() == runs.size());
  REQUIRE(keys.input_rows.size() == keys.tables.size());
  std::vector<std::size_t> input_rows;
  for (std::size_t table = 0; table < keys.tables.size(); ++table) {
    CHECK(static_cast<std::size_t>(keys.tables[table].num_rows()) ==
          sort_key_sample::key_row_count(keys.input_rows[table], keys.stride));
    input_rows.push_back(keys.input_rows[table]);
  }
  std::sort(input_rows.begin(), input_rows.end());
  CHECK(input_rows == std::vector<std::size_t>{1, 3, 200, 1000});
  CHECK(std::accumulate(input_rows.begin(), input_rows.end(), std::size_t{0}) == keys.input.rows);
}

TEST_CASE("Sort key sample keeps one row a batch when there are more batches than its cap",
          "[sort_key_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  constexpr std::size_t max_key_rows = 4;
  std::vector<run> runs;
  for (std::int32_t i = 0; i < 8; ++i) {
    runs.push_back({i * 100, 2});
  }

  sort_key_sample sample(max_key_rows);
  for (auto const& r : runs) {
    auto batch = sorted_batch(*space, r);
    add(sample, *batch, *space);
  }

  // The stride stops doubling at one row a batch: the store is never left without key rows.
  CHECK(sample.stride() == 2);
  CHECK(sample.host_key_rows() == runs.size());
  CHECK(kept(sample, *space) == rows_at(runs, 2));
  CHECK(kept(sample, *space) == std::vector<std::int32_t>{1, 101, 201, 301, 401, 501, 601, 701});
}

TEST_CASE("Sort key sample keeps one row a batch when their keys alone pass its byte cap",
          "[sort_key_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  constexpr std::size_t key_bytes     = 1024;
  constexpr std::size_t max_key_bytes = 4 * key_bytes;
  std::vector<run> runs;
  for (std::int32_t i = 0; i < 8; ++i) {
    runs.push_back({i * 100, 2});
  }

  sort_key_sample sample(1024, max_key_bytes);
  for (auto const& r : runs) {
    auto batch = sorted_long_key_batch(*space, r, key_bytes);
    add(sample, *batch, *space);
  }

  std::vector<std::string> expected;
  for (auto const value : rows_at(runs, 2)) {
    expected.push_back(long_key(value, key_bytes));
  }
  CHECK(sample.stride() == 2);
  CHECK(sample.host_key_rows() == runs.size());
  CHECK(sample.host_key_bytes() > max_key_bytes);
  CHECK(kept_long_keys(sample, *space) == expected);
}

TEST_CASE("Sort key sample holds its cap when several threads add batches", "[sort_key_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  constexpr std::size_t max_key_rows = 64;
  constexpr std::size_t num_threads  = 4;
  std::vector<run> runs;
  std::vector<std::shared_ptr<cucascade::data_batch>> batches;
  for (std::int32_t i = 0; i < 32; ++i) {
    runs.push_back({i * 10000, 1024});
    batches.push_back(sorted_batch(*space, runs.back()));
  }

  sort_key_sample sample(max_key_rows);
  std::vector<std::exception_ptr> errors(num_threads);
  std::vector<std::thread> threads;
  for (std::size_t t = 0; t < num_threads; ++t) {
    threads.emplace_back([&, t] {
      try {
        rmm::cuda_stream stream;
        for (auto i = t; i < batches.size(); i += num_threads) {
          add(sample, *batches[i], *space, ::cuda::stream_ref{stream.value()});
        }
      } catch (...) {
        errors[t] = std::current_exception();
      }
    });
  }
  for (auto& thread : threads) {
    thread.join();
  }
  for (auto const& error : errors) {
    if (error) { std::rethrow_exception(error); }
  }

  auto const stride = smallest_stride(runs, max_key_rows);
  CHECK(sample.host_key_rows() <= max_key_rows);
  CHECK(sample.stride() == stride);
  CHECK(kept(sample, *space) == rows_at(runs, stride));
}

TEST_CASE("Sort key sample counts a batch that is added again once", "[sort_key_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  std::vector<run> const runs{{0, 500}, {1000, 700}};

  sort_key_sample sample(128);
  auto first  = sorted_batch(*space, runs[0]);
  auto second = sorted_batch(*space, runs[1]);
  add(sample, *first, *space);
  add(sample, *second, *space);
  add(sample, *first, *space);

  CHECK(sample.seen().batches == 2);
  CHECK(sample.seen().rows == 1200);
  CHECK(kept(sample, *space) == rows_at(runs, smallest_stride(runs, 128)));
}

TEST_CASE("Sort key sample keeps nothing once closed", "[sort_key_sample]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  std::vector<run> const runs{{0, 64}};

  sort_key_sample sample;
  auto first = sorted_batch(*space, runs[0]);
  add(sample, *first, *space);
  sample.close();
  auto late = sorted_batch(*space, run{100, 64});
  add(sample, *late, *space);

  CHECK(sample.seen().batches == 1);
  CHECK(kept(sample, *space) == rows_at(runs, 1));
  sample.clear();
  CHECK(sample.on_device(*space, cudf::get_default_stream()).tables.empty());
}
