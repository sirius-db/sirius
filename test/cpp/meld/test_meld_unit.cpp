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

// sirius::meld::meld_unit over cuDF tables on the GPU: a filter, a product and two aggregates,
// over columns Meld reads where cuDF holds them. The values are dyadic, so every sum is exact.

#include "catch.hpp"
#include "compression/device_compressed_blob.hpp"
#include "meld/meld_unit.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/error.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <cuda_runtime_api.h>

#include <api/simpatico_codegen.hpp>

#include <array>
#include <barrier>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

constexpr char const* filtered_sum_plan = R"(
meld.plan version "0.99.0" {
  meld.extension_urn @comparison
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_comparison.yaml"
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml"
  meld.extension_urn @aggregate
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_aggregate_generic.yaml"
  meld.function @lt in @comparison "lt:fp64_fp64"
  meld.function @multiply in @arithmetic "multiply:fp64_fp64"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @count in @aggregate "count:"

  meld.root names ["total", "rows"] {
    %t = meld.named_table ["t"] columns ["x", "y"]
        : !meld.relation<!meld.nullable<f64>, f64>
    %kept = meld.filter %t {
    ^bb0(%x: !meld.nullable<f64>, %y: f64):
      %limit = meld.literal 4.0 : f64
      %small = meld.call @lt(%x, %limit) : (!meld.nullable<f64>, f64) -> !meld.nullable<i1>
      meld.yield %small : !meld.nullable<i1>
    }
    %products = meld.project %kept {
    ^bb0(%x: !meld.nullable<f64>, %y: f64):
      %product = meld.call @multiply(%x, %y) : (!meld.nullable<f64>, f64) -> !meld.nullable<f64>
      meld.yield %product : !meld.nullable<f64>
    } : !meld.relation<!meld.nullable<f64>>
    %answer = meld.aggregate %products keys {
    ^bb0(%product: !meld.nullable<f64>):
      meld.yield
    } measures {
    ^bb0(%product: !meld.nullable<f64>):
      %total = meld.measure all @sum(%product) : (!meld.nullable<f64>) -> !meld.nullable<f64>
      %rows = meld.measure all @count() : () -> i64
      meld.yield %total, %rows : !meld.nullable<f64>, i64
    } : !meld.relation<!meld.nullable<f64>, i64>
    meld.yield %answer : !meld.relation<!meld.nullable<f64>, i64>
  }
}
)";

constexpr char const* grouped_sum_plan = R"(
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml"
  meld.extension_urn @aggregate
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_aggregate_generic.yaml"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @count in @aggregate "count:"

  meld.root names ["x", "total", "rows"] {
    %t = meld.named_table ["t"] columns ["x", "y"] : !meld.relation<i64, f64>
    %answer = meld.aggregate %t keys {
    ^bb0(%x: i64, %y: f64):
      meld.yield %x : i64
    } measures {
    ^bb0(%x: i64, %y: f64):
      %total = meld.measure all @sum(%y) : (f64) -> !meld.nullable<f64>
      %rows = meld.measure all @count() : () -> i64
      meld.yield %total, %rows : !meld.nullable<f64>, i64
    } : !meld.relation<i64, !meld.nullable<f64>, i64>
    meld.yield %answer : !meld.relation<i64, !meld.nullable<f64>, i64>
  }
}
)";

// The grouped sum without its key, which Meld chooses among the columns on the host.
constexpr char const* chosen_grouped_sum_plan = R"(
meld.plan version "0.99.0" {
  meld.extension_urn @arithmetic
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_arithmetic.yaml"
  meld.extension_urn @aggregate
      "https://github.com/substrait-io/substrait/blob/main/extensions/functions_aggregate_generic.yaml"
  meld.function @sum in @arithmetic "sum:fp64"
  meld.function @count in @aggregate "count:"

  meld.root names ["total", "rows"] {
    %t = meld.named_table ["t"] columns ["x", "y"] : !meld.relation<i64, f64>
    %grouped = meld.aggregate %t keys {
    ^bb0(%x: i64, %y: f64):
      meld.yield %x : i64
    } measures {
    ^bb0(%x: i64, %y: f64):
      %total = meld.measure all @sum(%y) : (f64) -> !meld.nullable<f64>
      %rows = meld.measure all @count() : () -> i64
      meld.yield %total, %rows : !meld.nullable<f64>, i64
    } : !meld.relation<i64, !meld.nullable<f64>, i64>
    %chosen = meld.project %grouped {
    ^bb0(%x: i64, %total: !meld.nullable<f64>, %rows: i64):
      meld.yield %total, %rows : !meld.nullable<f64>, i64
    } : !meld.relation<!meld.nullable<f64>, i64>
    meld.yield %chosen : !meld.relation<!meld.nullable<f64>, i64>
  }
}
)";

std::unique_ptr<cudf::column> longs(std::vector<std::int64_t> const& values)
{
  auto column = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64},
                                          static_cast<cudf::size_type>(values.size()));
  cudaMemcpy(column->mutable_view().data<std::int64_t>(),
             values.data(),
             values.size() * sizeof(std::int64_t),
             cudaMemcpyHostToDevice);
  return column;
}

template <typename T>
std::vector<T> host_values(cudf::column_view const& column)
{
  std::vector<T> values(column.size());
  cudaMemcpy(values.data(), column.data<T>(), values.size() * sizeof(T), cudaMemcpyDeviceToHost);
  return values;
}

std::unique_ptr<cudf::column> doubles(std::vector<double> const& values,
                                      std::vector<bool> const& valid = {})
{
  auto stream = cudf::get_default_stream();
  auto column = cudf::make_numeric_column(cudf::data_type{cudf::type_id::FLOAT64},
                                          static_cast<cudf::size_type>(values.size()),
                                          cudf::mask_state::UNALLOCATED,
                                          stream);
  cudaMemcpy(column->mutable_view().data<double>(),
             values.data(),
             values.size() * sizeof(double),
             cudaMemcpyHostToDevice);
  if (!valid.empty()) {
    std::vector<cudf::bitmask_type> mask(
      cudf::bitmask_allocation_size_bytes(values.size()) / sizeof(cudf::bitmask_type), 0);
    cudf::size_type nulls = 0;
    for (std::size_t row = 0; row < valid.size(); ++row) {
      if (valid[row]) {
        mask[row / 32] |= cudf::bitmask_type{1} << (row % 32);
      } else {
        ++nulls;
      }
    }
    auto device_mask =
      cudf::create_null_mask(column->size(), cudf::mask_state::UNINITIALIZED, stream);
    cudaMemcpy(device_mask.data(),
               mask.data(),
               mask.size() * sizeof(cudf::bitmask_type),
               cudaMemcpyHostToDevice);
    column->set_null_mask(std::move(device_mask), nulls);
  }
  stream.sync();
  return column;
}

template <typename T>
std::optional<T> scalar_at(cudf::column_view const& column)
{
  REQUIRE(column.size() == 1);
  if (column.has_nulls()) { return std::nullopt; }
  T value;
  cudaMemcpy(&value, column.data<T>(), sizeof(T), cudaMemcpyDeviceToHost);
  return value;
}

std::unique_ptr<sirius::meld::meld_unit> checked(std::string plan)
{
  std::string why;
  auto unit = sirius::meld::meld_unit::check(std::move(plan), {"x", "y"}, why);
  INFO(why);
  REQUIRE(unit);
  return unit;
}

}  // namespace

TEST_CASE("meld_unit learns the answer's types when it checks a plan", "[meld_unit]")
{
  auto unit = checked(filtered_sum_plan);
  REQUIRE(unit->answer_types().size() == 2);
  CHECK(unit->answer_types()[0] == cudf::data_type{cudf::type_id::FLOAT64});
  CHECK(unit->answer_types()[1] == cudf::data_type{cudf::type_id::INT64});
}

TEST_CASE("meld_unit keeps how long checking its plan took", "[meld_unit]")
{
  CHECK(checked(filtered_sum_plan)->check_time() > std::chrono::nanoseconds::zero());
}

TEST_CASE("meld_unit runs a plan over a batch on the GPU", "[meld_unit]")
{
  auto unit = checked(filtered_sum_plan);
  auto x    = doubles({0.5, 1.25, 8.0, 3.75, 2.0, 16.0}, {true, true, true, true, false, true});
  auto y    = doubles({2.0, 4.0, 1.0, 0.5, 64.0, 1.0});
  cudf::table_view batch({x->view(), y->view()});

  auto answer =
    unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  REQUIRE(answer->num_columns() == 2);
  // Rows 0, 1 and 3 pass; row 4 is NULL and does not.
  CHECK(scalar_at<double>(answer->view().column(0)) == 0.5 * 2.0 + 1.25 * 4.0 + 3.75 * 0.5);
  CHECK(scalar_at<std::int64_t>(answer->view().column(1)) == 3);
}

TEST_CASE("meld_unit parses its plan once for every batch it runs over", "[meld_unit]")
{
  auto const before = sirius::meld::meld_unit::plans_parsed();
  auto unit         = checked(filtered_sum_plan);
  auto x            = doubles({0.5, 1.25, 8.0});
  auto y            = doubles({2.0, 4.0, 1.0});
  cudf::table_view batch({x->view(), y->view()});

  for (int run = 0; run < 3; ++run) {
    auto answer =
      unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
    CHECK(scalar_at<double>(answer->view().column(0)) == 0.5 * 2.0 + 1.25 * 4.0);
  }
  CHECK(sirius::meld::meld_unit::plans_parsed() - before == 1);
}

TEST_CASE("meld_unit keeps the copies of its plan runs at the same time parsed", "[meld_unit]")
{
  constexpr std::size_t runs = 8;
  auto const before          = sirius::meld::meld_unit::plans_parsed();
  auto unit                  = checked(filtered_sum_plan);
  auto x                     = doubles({0.5, 1.25, 8.0});
  auto y                     = doubles({2.0, 4.0, 1.0});
  cudf::table_view batch({x->view(), y->view()});
  auto const expected = 0.5 * 2.0 + 1.25 * 4.0;

  // Rounds of runs started together, so that runs take copies while others hold theirs, and later
  // rounds find the copies earlier ones handed back.
  for (int round = 0; round < 3; ++round) {
    std::barrier start(static_cast<std::ptrdiff_t>(runs));
    std::array<double, runs> answers{};
    std::vector<std::thread> threads;
    for (std::size_t run = 0; run < runs; ++run) {
      // Catch's assertions are not to be made off the test's thread.
      threads.emplace_back([&, run] {
        rmm::cuda_stream stream;
        start.arrive_and_wait();
        auto answer = unit->run(batch, stream, cudf::get_current_device_resource_ref());
        stream.synchronize();
        cudaMemcpy(&answers[run],
                   answer->view().column(0).data<double>(),
                   sizeof(double),
                   cudaMemcpyDeviceToHost);
      });
    }
    for (auto& thread : threads) {
      thread.join();
    }
    for (auto const answer : answers) {
      CHECK(answer == expected);
    }
  }
  auto const parsed = sirius::meld::meld_unit::plans_parsed() - before;
  CHECK(parsed >= 1);
  CHECK(parsed <= runs);

  auto answer =
    unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  CHECK(scalar_at<double>(answer->view().column(0)) == expected);
  CHECK(sirius::meld::meld_unit::plans_parsed() - before == parsed);
}

TEST_CASE("meld_unit takes a grouped answer Meld leaves on the GPU", "[meld_unit]")
{
  auto unit = checked(grouped_sum_plan);
  auto x    = longs({7, 3, 7, 9, 3, 7});
  auto y    = doubles({1.0, 2.0, 4.0, 8.0, 16.0, 32.0});
  cudf::table_view batch({x->view(), y->view()});

  auto const left = sirius::meld::meld_unit::answers_left_on_device();
  auto const rows = sirius::meld::meld_unit::rows_answered();
  auto answer =
    unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  CHECK(sirius::meld::meld_unit::answers_left_on_device() == left + 1);
  CHECK(sirius::meld::meld_unit::rows_answered() == rows + 3);

  // In the order of the slots the groups took, which is no order of the keys.
  REQUIRE(answer->num_rows() == 3);
  auto keys   = host_values<std::int64_t>(answer->view().column(0));
  auto totals = host_values<double>(answer->view().column(1));
  auto counts = host_values<std::int64_t>(answer->view().column(2));
  std::map<std::int64_t, std::pair<double, std::int64_t>> groups;
  for (std::size_t row = 0; row < keys.size(); ++row) {
    groups[keys[row]] = {totals[row], counts[row]};
  }
  CHECK(groups == std::map<std::int64_t, std::pair<double, std::int64_t>>{
                    {3, {18.0, 2}}, {7, {37.0, 3}}, {9, {8.0, 1}}});
  CHECK(answer->view().column(1).null_count() == 0);
}

TEST_CASE("meld_unit copies over the one row an ungrouped aggregate is folded to", "[meld_unit]")
{
  auto unit = checked(filtered_sum_plan);
  auto x    = doubles({0.5, 8.0});
  auto y    = doubles({2.0, 1.0});
  cudf::table_view batch({x->view(), y->view()});

  auto const left = sirius::meld::meld_unit::answers_left_on_device();
  auto answer =
    unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  CHECK(sirius::meld::meld_unit::answers_left_on_device() == left);
  CHECK(scalar_at<double>(answer->view().column(0)) == 1.0);
}

TEST_CASE("meld_unit takes the device memory of a run from the resource it is given", "[meld_unit]")
{
  auto unit = checked(filtered_sum_plan);
  auto x    = doubles({0.5, 1.25, 8.0, 3.75, 2.0, 16.0}, {true, true, true, true, false, true});
  auto y    = doubles({2.0, 4.0, 1.0, 0.5, 64.0, 1.0});
  cudf::table_view batch({x->view(), y->view()});
  rmm::mr::statistics_resource_adaptor allocations{
    cuda::mr::any_resource<cuda::mr::device_accessible>{cudf::get_current_device_resource_ref()}};

  auto answer =
    unit->run(batch, cudf::get_default_stream(), rmm::device_async_resource_ref{allocations});
  CHECK(scalar_at<std::int64_t>(answer->view().column(1)) == 3);
  answer.reset();
  // More than the answer's three buffers, and Meld has given its own back.
  CHECK(allocations.get_allocations_counter().total > 3);
  CHECK(allocations.get_allocations_counter().value == 0);
}

TEST_CASE("meld_unit fails a run the resource it is given cannot hold, as Sirius retries",
          "[meld_unit]")
{
  auto unit = checked(filtered_sum_plan);
  auto x    = doubles({0.5, 1.25, 8.0});
  auto y    = doubles({2.0, 4.0, 1.0});
  cudf::table_view batch({x->view(), y->view()});
  rmm::mr::limiting_resource_adaptor tiny{
    cuda::mr::any_resource<cuda::mr::device_accessible>{cudf::get_current_device_resource_ref()},
    1};

  CHECK_THROWS_AS(
    unit->run(batch, cudf::get_default_stream(), rmm::device_async_resource_ref{tiny}),
    rmm::out_of_memory);
}

TEST_CASE("meld_unit answers a batch no group is in with no rows", "[meld_unit]")
{
  auto unit = checked(grouped_sum_plan);
  auto x    = longs({});
  auto y    = doubles({});
  cudf::table_view batch({x->view(), y->view()});

  auto answer =
    unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  CHECK(answer->num_columns() == 3);
  CHECK(answer->num_rows() == 0);
}

TEST_CASE("meld_unit answers no rows for a batch no group is in, when Meld finishes on the host",
          "[meld_unit]")
{
  auto unit = checked(chosen_grouped_sum_plan);
  auto x    = longs({});
  auto y    = doubles({});
  cudf::table_view batch({x->view(), y->view()});

  auto const left = sirius::meld::meld_unit::answers_left_on_device();
  auto answer =
    unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  // Copied over, as one chunk per column, empty or not.
  CHECK(sirius::meld::meld_unit::answers_left_on_device() == left);
  REQUIRE(answer->num_columns() == 2);
  CHECK(answer->num_rows() == 0);
  CHECK(answer->view().column(0).type() == cudf::data_type{cudf::type_id::FLOAT64});
  CHECK(answer->view().column(1).type() == cudf::data_type{cudf::type_id::INT64});
}

TEST_CASE("meld_unit reads a sliced batch from its offset", "[meld_unit]")
{
  auto unit = checked(filtered_sum_plan);
  auto x    = doubles({0.5, 1.25, 8.0, 3.75, 2.0, 16.0}, {true, true, true, true, false, true});
  auto y    = doubles({2.0, 4.0, 1.0, 0.5, 64.0, 1.0});
  cudf::table_view whole({x->view(), y->view()});
  auto batch = cudf::slice(whole, {3, 6}).front();

  auto answer =
    unit->run(batch, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  CHECK(scalar_at<double>(answer->view().column(0)) == 3.75 * 0.5);
  CHECK(scalar_at<std::int64_t>(answer->view().column(1)) == 1);
}

TEST_CASE("meld_unit decodes the columns of a compressed batch as it runs", "[meld_unit]")
{
  auto unit = checked(filtered_sum_plan);
  std::vector<double> xs;
  std::vector<bool> valid;
  std::vector<double> ys;
  double total            = 0.0;
  std::int64_t rows_taken = 0;
  for (int row = 0; row < 5000; ++row) {
    xs.push_back(0.25 * (row % 29));
    valid.push_back(row % 7 != 2);
    ys.push_back(0.5 * (row % 13));
    if (valid.back() && xs.back() < 4.0) {
      total += xs.back() * ys.back();
      ++rows_taken;
    }
  }
  auto x = doubles(xs, valid);
  auto y = doubles(ys);
  // A layout Meld reads where it lies, and one it does not, so the batch binds both ways.
  auto compressed =
    simpatico::compress_with_plan(cudf::table_view({y->view(), x->view()}),
                                  "input -> identity\n---\n"
                                  "input -> for -> deltas, references\nfor.deltas -> bitpack\n",
                                  cudf::get_default_stream(),
                                  cudf::get_current_device_resource_ref());
  std::array<std::size_t, 2> const columns{1, 0};

  auto const encoded_before = sirius::meld::meld_unit::columns_read_encoded();
  auto answer               = unit->run(
    compressed, columns, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  CHECK(sirius::meld::meld_unit::columns_read_encoded() == encoded_before + 1);
  CHECK(scalar_at<double>(answer->view().column(0)) == total);
  CHECK(scalar_at<std::int64_t>(answer->view().column(1)) == rows_taken);
}

TEST_CASE("a pinned chunk works out how Meld reads a column once, for every batch of it",
          "[meld_unit]")
{
  auto values = doubles({0.25, 0.5, 0.75, 1.0});
  sirius::compressed_device_blob blob;
  blob.table = simpatico::compress_with_plan(
    cudf::table_view({values->view(), values->view()}),
    "input -> identity\n---\ninput -> for -> deltas, references\nfor.deltas -> bitpack\n",
    cudf::get_default_stream(),
    cudf::get_current_device_resource_ref());
  auto const stream = cudf::get_default_stream();
  auto const first  = blob.fused_encoding(1, stream);
  REQUIRE(first);
  CHECK(blob.fused_encoding(1, stream) == first);
  CHECK_FALSE(blob.fused_encoding(0, stream));
}

TEST_CASE("meld_unit refuses a plan that reads a column the batches do not have", "[meld_unit]")
{
  std::string why;
  auto unit = sirius::meld::meld_unit::check(filtered_sum_plan, {"x"}, why);
  CHECK_FALSE(unit);
  CHECK(why.find("'y'") != std::string::npos);
}

TEST_CASE("meld_unit says why Meld cannot read a plan", "[meld_unit]")
{
  std::string why;
  auto unit = sirius::meld::meld_unit::check("meld.plan nonsense", {"x", "y"}, why);
  CHECK_FALSE(unit);
  CHECK(why.find("Meld cannot read the plan") != std::string::npos);
}
