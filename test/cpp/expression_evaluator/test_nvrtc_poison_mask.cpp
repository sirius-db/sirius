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

/**
 * @file test_nvrtc_poison_mask.cpp
 * @brief `sirius::nvrtc::poison_mask` keeps, unites and drops the poisoned rows it is told to, for
 *        every row count around a bitmask word, and is empty exactly when no row is poisoned.
 *
 * Every expectation comes from a host oracle over `std::vector<bool>`.
 */

#include "ast_test_support.hpp"

#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/column/column_view.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/types.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <expression/function_id.hpp>
#include <expression_evaluator/nvrtc/overflow_site.hpp>
#include <expression_evaluator/nvrtc/poison_mask.hpp>
#include <helper/logical_type.hpp>
#include <sirius/exception.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

using namespace sirius::expr_test;
using sirius::logical_type;
using sirius::type_id;
using sirius::nvrtc::overflow_site;
using sirius::nvrtc::poison_mask;
using sirius::nvrtc::row_test;

namespace {

/** The device resources of one test case. */
struct device_fixture {
  rmm::mr::cuda_async_memory_resource mr;
  rmm::cuda_stream stream;
};

/** Two operations whose addresses serve as distinct overflow sites. */
struct site_fixture {
  std::unique_ptr<ast_node> sum = [] {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, logical_type::make(type_id::INTEGER)));
    args.push_back(make_int_const(1));
    return make_func(
      sirius::function_id::add, std::move(args), logical_type::make(type_id::INTEGER));
  }();
  std::unique_ptr<ast_node> narrowing =
    make_cast(make_ref_typed(0, logical_type::make(type_id::INTEGER)),
              logical_type::make(type_id::SMALLINT),
              false);

  [[nodiscard]] overflow_site sum_site() const { return &sum->get<sirius::ast::function_call>(); }
  [[nodiscard]] overflow_site cast_site() const { return &narrowing->get<sirius::ast::cast>(); }
};

/** Returns the device bitmask of @p bits, padded as cuDF pads a null mask. */
[[nodiscard]] sirius::bitmask_buffer make_bitmask(std::vector<bool> const& bits,
                                                  device_fixture& gpu)
{
  auto const rows = static_cast<cudf::size_type>(bits.size());
  std::vector<cudf::bitmask_type> host(
    cudf::bitmask_allocation_size_bytes(rows) / sizeof(cudf::bitmask_type), 0U);
  for (std::size_t i = 0; i < bits.size(); ++i) {
    if (bits[i]) { host[i / 32] |= 1U << (i % 32); }
  }
  auto mask = cudf::create_null_mask(rows, cudf::mask_state::UNINITIALIZED, gpu.stream, gpu.mr);
  REQUIRE(cudaMemcpy(mask.data(),
                     host.data(),
                     host.size() * sizeof(cudf::bitmask_type),
                     cudaMemcpyHostToDevice) == cudaSuccess);
  return mask;
}

/** Returns the mask whose poisoned rows are @p poisoned; the empty mask when none is. */
[[nodiscard]] poison_mask make_poison(std::vector<bool> const& poisoned,
                                      std::vector<overflow_site> sites,
                                      device_fixture& gpu)
{
  if (std::ranges::none_of(poisoned, [](bool bit) { return bit; })) { return {}; }
  return poison_mask{
    make_bitmask(poisoned, gpu), static_cast<cudf::size_type>(poisoned.size()), std::move(sites)};
}

/** Returns the poisoned rows of @p mask over @p rows rows. */
[[nodiscard]] std::vector<bool> poisoned_rows(poison_mask const& mask,
                                              std::size_t rows,
                                              device_fixture& gpu)
{
  std::vector<bool> poisoned(rows, false);
  if (mask.empty()) { return poisoned; }
  gpu.stream.synchronize();
  std::vector<cudf::bitmask_type> host(
    static_cast<std::size_t>(cudf::num_bitmask_words(static_cast<cudf::size_type>(rows))));
  REQUIRE(cudaMemcpy(host.data(),
                     mask.bits(),
                     host.size() * sizeof(cudf::bitmask_type),
                     cudaMemcpyDeviceToHost) == cudaSuccess);
  for (std::size_t i = 0; i < rows; ++i) {
    poisoned[i] = ((host[i / 32] >> (i % 32)) & 1U) != 0U;
  }
  return poisoned;
}

/** Returns a BOOL8 column of @p values; a nullopt row is NULL. */
[[nodiscard]] std::unique_ptr<cudf::column> make_selector(
  std::vector<std::optional<bool>> const& values, device_fixture& gpu)
{
  auto const rows = static_cast<cudf::size_type>(values.size());
  std::vector<bool> valid(values.size());
  std::vector<std::uint8_t> payload(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    valid[i] = values[i].has_value();
    // A NULL row's payload says TRUE, so a selection that read it would show.
    payload[i] = values[i].value_or(true) ? 1 : 0;
  }
  auto const null_count = static_cast<cudf::size_type>(std::ranges::count(valid, false));
  auto column           = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::BOOL8},
    rows,
    null_count == 0 ? cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, gpu.stream, gpu.mr)
                              : make_bitmask(valid, gpu),
    null_count,
    gpu.stream,
    gpu.mr);
  REQUIRE(cudaMemcpy(column->mutable_view().head<std::uint8_t>(),
                     payload.data(),
                     payload.size(),
                     cudaMemcpyHostToDevice) == cudaSuccess);
  return column;
}

/** Row `i` of a pattern that differs between neighbouring rows and between `salt` values. */
[[nodiscard]] bool pattern_bit(std::size_t i, std::size_t salt)
{
  return ((i * 2654435761U + salt * 40503U) >> 7) % 3 == 0;
}

}  // namespace

TEST_CASE("poison_mask - an empty mask costs nothing and changes nothing",
          "[nvrtc_jit][poison_mask]")
{
  device_fixture gpu;
  site_fixture const sites;
  std::vector<bool> const poisoned{false, true, false, false, true};

  poison_mask const none;
  CHECK(none.empty());
  CHECK(none.bits() == nullptr);
  CHECK(none.sites().empty());

  // Selecting between empty masks reads no selector: this one points at host memory.
  std::array<std::uint8_t, 5> const host_bytes{};
  cudf::column_view const unread{
    cudf::data_type{cudf::type_id::BOOL8}, 5, host_bytes.data(), nullptr, 0};
  CHECK(poison_mask::select(unread, row_test::is_true, {}, {}, gpu.stream, gpu.mr).empty());

  auto mask = make_poison(poisoned, {sites.sum_site()}, gpu);
  REQUIRE_FALSE(mask.empty());
  auto const* const bits_before = mask.bits();
  mask.merge({}, gpu.stream, gpu.mr);
  CHECK(mask.bits() == bits_before);
  CHECK(poisoned_rows(mask, poisoned.size(), gpu) == poisoned);

  poison_mask adopted;
  adopted.merge(std::move(mask), gpu.stream, gpu.mr);
  CHECK(adopted.bits() == bits_before);
  CHECK(std::ranges::equal(adopted.sites(), std::vector<overflow_site>{sites.sum_site()}));
}

TEST_CASE("poison_mask - merge unites the poisoned rows and the overflow sites",
          "[nvrtc_jit][poison_mask]")
{
  auto const rows =
    GENERATE(std::size_t{1}, std::size_t{31}, std::size_t{32}, std::size_t{33}, std::size_t{1025});
  CAPTURE(rows);
  device_fixture gpu;
  site_fixture const sites;
  std::vector<bool> left(rows);
  std::vector<bool> right(rows);
  std::vector<bool> expected(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    left[i]     = pattern_bit(i, 1);
    right[i]    = pattern_bit(i, 2);
    expected[i] = left[i] || right[i];
  }
  // The edges of the batch are poisoned on one side each.
  left.front()     = true;
  right.back()     = true;
  expected.front() = expected.back() = true;

  auto mask = make_poison(left, {sites.sum_site()}, gpu);
  mask.merge(make_poison(right, {sites.cast_site(), sites.sum_site()}, gpu), gpu.stream, gpu.mr);
  CHECK(poisoned_rows(mask, rows, gpu) == expected);
  CHECK(std::ranges::equal(mask.sites(),
                           std::vector<overflow_site>{sites.sum_site(), sites.cast_site()}));
}

TEST_CASE("poison_mask - select takes each row's poison from the mask its selector row names",
          "[nvrtc_jit][poison_mask]")
{
  auto const rows =
    GENERATE(std::size_t{1}, std::size_t{31}, std::size_t{32}, std::size_t{33}, std::size_t{1025});
  auto const test = GENERATE(row_test::is_true, row_test::is_null);
  // Which of the two masks hold poison; a mask without poison is the empty mask.
  auto const has_passing = GENERATE(true, false);
  auto const has_failing = GENERATE(true, false);
  auto const sliced      = GENERATE(false, true);
  CAPTURE(rows, static_cast<int>(test), has_passing, has_failing, sliced);
  device_fixture gpu;
  site_fixture const sites;

  // A sliced selector starts 3 rows into its column.
  std::size_t const lead = sliced ? 3 : 0;
  std::vector<std::optional<bool>> selector_values(lead + rows);
  for (std::size_t i = 0; i < selector_values.size(); ++i) {
    switch ((i * 7 + i / 5) % 3) {
      case 0: selector_values[i] = true; break;
      case 1: selector_values[i] = false; break;
      default: selector_values[i] = std::nullopt; break;
    }
  }
  auto const selector_column = make_selector(selector_values, gpu);
  auto const selector =
    cudf::slice(selector_column->view(),
                {static_cast<cudf::size_type>(lead), static_cast<cudf::size_type>(lead + rows)},
                gpu.stream)
      .front();

  std::vector<bool> passing(rows, false);
  std::vector<bool> failing(rows, false);
  std::vector<bool> expected(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    passing[i]        = has_passing && (pattern_bit(i, 3) || i == 0 || i + 1 == rows);
    failing[i]        = has_failing && (pattern_bit(i, 4) || i == 0 || i + 1 == rows);
    auto const& value = selector_values[lead + i];
    bool const passes = test == row_test::is_true ? value.value_or(false) : !value.has_value();
    expected[i]       = passes ? passing[i] : failing[i];
  }

  auto const selected     = poison_mask::select(selector,
                                            test,
                                            make_poison(passing, {sites.sum_site()}, gpu),
                                            make_poison(failing, {sites.cast_site()}, gpu),
                                            gpu.stream,
                                            gpu.mr);
  bool const any_expected = std::ranges::any_of(expected, [](bool bit) { return bit; });
  // Empty is exact: a mask is empty when, and only when, no row is left poisoned.
  CHECK(selected.empty() == !any_expected);
  CHECK(poisoned_rows(selected, rows, gpu) == expected);
  if (any_expected) {
    std::vector<overflow_site> expected_sites;
    if (has_passing) { expected_sites.push_back(sites.sum_site()); }
    if (has_failing) { expected_sites.push_back(sites.cast_site()); }
    CHECK(std::ranges::equal(selected.sites(), expected_sites));
  } else {
    CHECK(selected.sites().empty());
  }
}

TEST_CASE("poison_mask - true_where_poisoned replaces the value of exactly the poisoned rows",
          "[nvrtc_jit][poison_mask]")
{
  auto const rows =
    GENERATE(std::size_t{1}, std::size_t{31}, std::size_t{32}, std::size_t{33}, std::size_t{1025});
  auto const has_poison = GENERATE(true, false);
  auto const sliced     = GENERATE(false, true);
  CAPTURE(rows, has_poison, sliced);
  device_fixture gpu;
  site_fixture const sites;

  // A sliced condition starts 3 rows into its column.
  std::size_t const lead = sliced ? 3 : 0;
  std::vector<std::optional<bool>> condition_values(lead + rows);
  for (std::size_t i = 0; i < condition_values.size(); ++i) {
    switch ((i * 5 + i / 7) % 3) {
      case 0: condition_values[i] = false; break;
      case 1: condition_values[i] = std::nullopt; break;
      default: condition_values[i] = true; break;
    }
  }
  auto const condition_column = make_selector(condition_values, gpu);
  auto const condition =
    cudf::slice(condition_column->view(),
                {static_cast<cudf::size_type>(lead), static_cast<cudf::size_type>(lead + rows)},
                gpu.stream)
      .front();

  std::vector<bool> poisoned(rows, false);
  std::vector<std::optional<bool>> expected(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    poisoned[i] = has_poison && (pattern_bit(i, 5) || i == 0 || i + 1 == rows);
    expected[i] = poisoned[i] ? std::optional{true} : condition_values[lead + i];
  }

  auto const result = make_poison(poisoned, {sites.sum_site()}, gpu)
                        .true_where_poisoned(condition, gpu.stream, gpu.mr);
  REQUIRE(result->size() == static_cast<cudf::size_type>(rows));
  gpu.stream.synchronize();
  std::vector<std::uint8_t> payload(rows);
  REQUIRE(cudaMemcpy(payload.data(),
                     result->view().head<std::uint8_t>(),
                     payload.size(),
                     cudaMemcpyDeviceToHost) == cudaSuccess);
  std::vector<cudf::bitmask_type> validity(
    static_cast<std::size_t>(cudf::num_bitmask_words(result->size())), ~cudf::bitmask_type{0});
  if (result->nullable()) {
    REQUIRE(cudaMemcpy(validity.data(),
                       result->view().null_mask(),
                       validity.size() * sizeof(cudf::bitmask_type),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
  }
  std::vector<std::optional<bool>> actual(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    if (((validity[i / 32] >> (i % 32)) & 1U) != 0U) { actual[i] = payload[i] != 0; }
  }
  CHECK(actual == expected);
}

TEST_CASE("poison_mask - masks over different row counts are rejected", "[nvrtc_jit][poison_mask]")
{
  device_fixture gpu;
  site_fixture const sites;
  auto short_mask = make_poison({true, false, true}, {sites.sum_site()}, gpu);
  CHECK_THROWS_AS(
    short_mask.merge(make_poison({true, false, true, true}, {}, gpu), gpu.stream, gpu.mr),
    sirius::internal_exception);
  auto const selector = make_selector({true, false, true, true}, gpu);
  CHECK_THROWS_AS(poison_mask::select(selector->view(),
                                      row_test::is_true,
                                      make_poison({true, false, true}, {}, gpu),
                                      {},
                                      gpu.stream,
                                      gpu.mr),
                  sirius::internal_exception);
  CHECK_THROWS_AS(make_poison({true, false, true}, {}, gpu)
                    .true_where_poisoned(selector->view(), gpu.stream, gpu.mr),
                  sirius::internal_exception);
}
