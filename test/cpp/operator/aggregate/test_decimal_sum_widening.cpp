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
 * @file test_decimal_sum_widening.cpp
 * @brief Direct tests of sums_needing_widening, the exact overflow proof that decides
 * whether a DECIMAL32/DECIMAL64 SUM input or an INT64 wide integer SUM input must be widened, and
 * of the merge-side checks for wide integer and decimal SUMs.
 *
 * The proof widens a column when rows * max|value| exceeds the storage width's maximum
 * (2^31 - 1 or 2^63 - 1). The extremes below sit exactly on that boundary, including the most
 * negative values (-2^31, -2^63), whose magnitude is one more than the maximum.
 *
 * The "aggregate slots" cases test all_slots_plain and has_slot over every aggregate_slot
 * alternative.
 */

#include "data/data_batch_utils.hpp"
#include "op/aggregate/aggregate_op_util.hpp"
#include "op/aggregate/gpu_aggregate_impl.hpp"
#include "op/aggregate/wide_integer_sum.hpp"
#include "op/sirius_physical_grouped_aggregate_merge.hpp"
#include "op/sirius_physical_ungrouped_aggregate_merge.hpp"
#include "operator/operator_test_utils.hpp"
#include "sirius/exception.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/groupby.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/table/table_view.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace {

using sirius::op::sums_needing_widening;

/// A column of type @p type whose rows hold @p values (the storage representation), all valid.
template <typename Rep>
std::unique_ptr<cudf::column> make_column(cudf::data_type type, std::vector<Rep> const& values)
{
  auto column = cudf::make_fixed_width_column(type,
                                              static_cast<cudf::size_type>(values.size()),
                                              cudf::mask_state::UNALLOCATED,
                                              cudf::get_default_stream(),
                                              cudf::get_current_device_resource_ref());
  REQUIRE(cudaMemcpy(column->mutable_view().data<Rep>(),
                     values.data(),
                     values.size() * sizeof(Rep),
                     cudaMemcpyHostToDevice) == cudaSuccess);
  return column;
}

std::unique_ptr<cudf::column> d64(std::vector<int64_t> const& values)
{
  return make_column(cudf::data_type{cudf::type_id::DECIMAL64, -2}, values);
}

std::unique_ptr<cudf::column> d32(std::vector<int32_t> const& values)
{
  return make_column(cudf::data_type{cudf::type_id::DECIMAL32, -2}, values);
}

/// Marks every row of @p column NULL.
void set_all_null(cudf::column& column)
{
  column.set_null_mask(cudf::create_null_mask(column.size(),
                                              cudf::mask_state::ALL_NULL,
                                              cudf::get_default_stream(),
                                              cudf::get_current_device_resource_ref()),
                       column.size());
}

/// Gives @p column (at most 32 rows) the validity @p bits: row i is valid when bit i is set.
void set_validity(cudf::column& column, uint32_t bits)
{
  column.set_null_mask(cudf::create_null_mask(column.size(),
                                              cudf::mask_state::ALL_VALID,
                                              cudf::get_default_stream(),
                                              cudf::get_current_device_resource_ref()),
                       0);
  REQUIRE(
    cudaMemcpy(column.mutable_view().null_mask(), &bits, sizeof(bits), cudaMemcpyHostToDevice) ==
    cudaSuccess);
  column.set_null_count(column.size() - std::popcount(bits));
}

/// The set of columns (by index) the proof says must be widened.
std::unordered_set<int> widened(std::vector<cudf::column_view> const& columns,
                                std::vector<int> const& candidates)
{
  return sums_needing_widening(cudf::table_view(columns),
                               candidates,
                               cudf::get_default_stream(),
                               cudf::get_current_device_resource_ref());
}

bool widens(std::unique_ptr<cudf::column> const& column)
{
  return widened({column->view()}, {0}).contains(0);
}

constexpr int64_t kMin64 = std::numeric_limits<int64_t>::min();
constexpr int64_t kMax64 = std::numeric_limits<int64_t>::max();
constexpr int32_t kMin32 = std::numeric_limits<int32_t>::min();
constexpr int32_t kMax32 = std::numeric_limits<int32_t>::max();

}  // namespace

TEST_CASE("decimal sum widening - DECIMAL64 extremes on the 2^63 - 1 boundary",
          "[aggregate][decimal_sum_overflow]")
{
  // One row of the most negative value has magnitude 2^63, one more than the limit.
  CHECK(widens(d64({kMin64})));
  CHECK_FALSE(widens(d64({kMin64 + 1})));  // magnitude 2^63 - 1 == limit
  CHECK_FALSE(widens(d64({kMax64})));      // 1 * (2^63 - 1) == limit
  CHECK(widens(d64({kMax64, 0})));         // 2 rows * (2^63 - 1) > limit
  // A mixed batch is bounded by its largest magnitude, whichever sign it has.
  CHECK(widens(d64({5, kMin64, 7})));
  CHECK_FALSE(widens(d64({kMin64 + 1})));
}

TEST_CASE("decimal sum widening - DECIMAL64 rows times magnitude around 2^63",
          "[aggregate][decimal_sum_overflow]")
{
  constexpr int64_t half = kMax64 / 2;       // 4611686018427387903
  CHECK_FALSE(widens(d64({half, half})));    // 2 * half = 2^63 - 2 < limit
  CHECK(widens(d64({half + 1, half + 1})));  // 2 * 2^62 = 2^63 > limit
  CHECK_FALSE(widens(d64({-half, -half})));  // negatives are bounded the same way
  CHECK(widens(d64({-(half + 1), -(half + 1)})));
}

TEST_CASE("decimal sum widening - DECIMAL32 extremes on the 2^31 - 1 boundary",
          "[aggregate][decimal_sum_overflow]")
{
  CHECK(widens(d32({kMin32})));            // magnitude 2^31 > limit
  CHECK_FALSE(widens(d32({kMin32 + 1})));  // magnitude 2^31 - 1 == limit
  CHECK_FALSE(widens(d32({kMax32})));
  CHECK(widens(d32({kMax32, 0})));
  constexpr int32_t half = kMax32 / 2;  // 1073741823
  CHECK_FALSE(widens(d32({half, half})));
  CHECK(widens(d32({half + 1, half + 1})));  // 2 * 2^30 = 2^31 > limit
  CHECK(widens(d32({-(half + 1), -(half + 1)})));
}

TEST_CASE("decimal sum widening - several candidates are decided independently",
          "[aggregate][decimal_sum_overflow]")
{
  auto narrow32 = d32({1, 2, 3});
  auto wide64   = d64({kMax64, 1, 1});
  auto narrow64 = d64({9999999999999999, 1, 1});  // 3 * 1e16 << 2^63
  auto result   = widened({narrow32->view(), wide64->view(), narrow64->view()}, {0, 1, 2});
  CHECK(result == std::unordered_set<int>{1});
  // Only the listed candidates are examined.
  CHECK(widened({narrow32->view(), wide64->view(), narrow64->view()}, {0, 2}).empty());
}

TEST_CASE("decimal sum widening - nulls, empty input and no candidates never widen",
          "[aggregate][decimal_sum_overflow]")
{
  // A column whose only large value is null has no valid extreme: nothing can overflow.
  auto all_null = d64({kMin64, kMin64});
  set_all_null(*all_null);
  CHECK_FALSE(widens(all_null));

  // The large value is null, so the valid ones decide: 3 rows * 5 is far below the limit.
  auto some_null = d64({kMin64, 5, 5});
  set_validity(*some_null, 0b110);  // row 0 invalid
  CHECK_FALSE(widens(some_null));

  CHECK_FALSE(widens(d64({})));  // zero rows
  auto column = d64({kMax64, kMax64});
  CHECK(widened({column->view()}, {}).empty());  // no candidates
}

TEST_CASE("decimal sum widening - a non-decimal candidate is rejected",
          "[aggregate][decimal_sum_overflow]")
{
  auto ints = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT32},
                                        4,
                                        cudf::mask_state::UNALLOCATED,
                                        cudf::get_default_stream(),
                                        cudf::get_current_device_resource_ref());
  CHECK_THROWS_AS(widened({ints->view()}, {0}), sirius::internal_exception);
}

namespace {

using sirius::op::sum_candidate;
using sirius::op::sum_may_overflow;
using sirius::op::sums_to_widen;

std::unordered_set<int> to_widen(std::vector<cudf::column_view> const& columns,
                                 std::vector<sum_candidate> const& candidates)
{
  return sums_to_widen(cudf::table_view(columns),
                       candidates,
                       cudf::get_default_stream(),
                       cudf::get_current_device_resource_ref());
}

}  // namespace

TEST_CASE("decimal sum widening - a plan-time bound decides from the row count alone",
          "[aggregate][decimal_sum_overflow]")
{
  auto const d64t = cudf::data_type{cudf::type_id::DECIMAL64, -2};
  auto const d32t = cudf::data_type{cudf::type_id::DECIMAL32, -2};
  CHECK_FALSE(sum_may_overflow(d64t, 0, std::numeric_limits<uint64_t>::max()));
  CHECK_FALSE(sum_may_overflow(d64t, 1, static_cast<uint64_t>(kMax64)));  // == limit
  CHECK(sum_may_overflow(d64t, 2, static_cast<uint64_t>(kMax64)));
  CHECK(sum_may_overflow(d64t, 1, uint64_t{1} << 63));  // |INT64_MIN|
  // A batch has fewer than 2^31 rows, so a magnitude up to 2^32 never overflows DECIMAL64.
  CHECK_FALSE(sum_may_overflow(d64t, kMax32, uint64_t{1} << 32));
  CHECK_FALSE(sum_may_overflow(d32t, 2, static_cast<uint64_t>(kMax32) / 2));  // 2^31 - 2
  CHECK(sum_may_overflow(d32t, 3, static_cast<uint64_t>(kMax32) / 2));
  // INT64 (a wide integer SUM) has the DECIMAL64 limit.
  auto const i64t = cudf::data_type{cudf::type_id::INT64};
  CHECK_FALSE(sum_may_overflow(i64t, 1, static_cast<uint64_t>(kMax64)));
  CHECK(sum_may_overflow(i64t, 2, static_cast<uint64_t>(kMax64)));
  CHECK_THROWS_AS(sum_may_overflow(cudf::data_type{cudf::type_id::INT32}, 1, 1),
                  sirius::internal_exception);
}

TEST_CASE("decimal sum widening - bounded columns are decided on the host, the rest measured",
          "[aggregate][decimal_sum_overflow]")
{
  auto const big   = d64({kMax64, 0});  // 2 rows * (2^63 - 1) > limit when measured
  auto const small = d64({5, 7});
  auto const ids   = [](std::initializer_list<int> columns) {
    return std::unordered_set<int>(columns);
  };
  // A bound is the planner's promise about the values; the column itself is not read.
  CHECK(to_widen({big->view()}, {{0, static_cast<uint64_t>(kMax64)}}) == ids({0}));
  CHECK(to_widen({small->view()}, {{0, 7}}).empty());
  // Without a bound the batch is measured.
  CHECK(to_widen({big->view()}, {{0, std::nullopt}}) == ids({0}));
  CHECK(to_widen({small->view()}, {{0, std::nullopt}}).empty());
  // One unproven candidate sends its whole column to measurement.
  CHECK(to_widen({big->view()}, {{0, 1}, {0, std::nullopt}}) == ids({0}));
  // Several bounded candidates on one column take the largest bound.
  CHECK(to_widen({small->view()}, {{0, 1}, {0, static_cast<uint64_t>(kMax64)}}) == ids({0}));
  // Columns are independent: a measured column beside a bounded one.
  CHECK(to_widen({big->view(), small->view()}, {{0, std::nullopt}, {1, 7}}) == ids({0}));
}

namespace {

using sirius::op::decimal_sums_to_narrow;
using sirius::op::narrowed_decimal_sum_type;

std::unique_ptr<cudf::column> narrow_d128(std::vector<__int128> const& values)
{
  return make_column(cudf::data_type{cudf::type_id::DECIMAL128, -2}, values);
}

std::unordered_set<int> to_narrow(std::vector<cudf::column_view> const& columns,
                                  std::vector<sum_candidate> const& candidates)
{
  return decimal_sums_to_narrow(cudf::table_view(columns),
                                candidates,
                                cudf::get_default_stream(),
                                cudf::get_current_device_resource_ref());
}

/// Whether the measured values of @p column let its SUM run over DECIMAL64.
bool narrows(std::unique_ptr<cudf::column> const& column)
{
  return to_narrow({column->view()}, {{0, std::nullopt}}).contains(0);
}

using sirius::op::is_wide_integer_sum;
using sirius::op::partial_sums_may_overflow;
using sirius::op::to_hugeint_carrier;
using sirius::op::wide_integer_sum_type;

std::unique_ptr<cudf::column> i64(std::vector<int64_t> const& values)
{
  return make_column(cudf::data_type{cudf::type_id::INT64}, values);
}

std::unique_ptr<cudf::column> i32(std::vector<int32_t> const& values)
{
  return make_column(cudf::data_type{cudf::type_id::INT32}, values);
}

std::unique_ptr<cudf::column> d128(std::vector<__int128_t> const& values)
{
  return make_column(wide_integer_sum_type(), values);
}

bool partials_may_overflow(std::unique_ptr<cudf::column> const& column)
{
  return partial_sums_may_overflow(
    column->view(), cudf::get_default_stream(), cudf::get_current_device_resource_ref());
}

std::unique_ptr<cudf::column> to_hugeint(std::unique_ptr<cudf::column> column)
{
  return to_hugeint_carrier(
    std::move(column), cudf::get_default_stream(), cudf::get_current_device_resource_ref());
}

std::vector<__int128_t> to_host_128(cudf::column_view const& column)
{
  return sirius::test::operator_utils::copy_column_to_host<__int128_t>(column,
                                                                       cudf::get_default_stream());
}

}  // namespace

TEST_CASE("decimal sum narrowing - only DECIMAL128 narrows, to DECIMAL64 at the same scale",
          "[aggregate][decimal_sum_overflow]")
{
  CHECK(narrowed_decimal_sum_type(cudf::data_type{cudf::type_id::DECIMAL128, -4}) ==
        cudf::data_type{cudf::type_id::DECIMAL64, -4});
  CHECK_FALSE(narrowed_decimal_sum_type(cudf::data_type{cudf::type_id::DECIMAL64, -2}));
  CHECK_FALSE(narrowed_decimal_sum_type(cudf::data_type{cudf::type_id::INT64}));
  auto const narrow64 = d64({1, 2});
  CHECK_THROWS_AS(to_narrow({narrow64->view()}, {{0, std::nullopt}}), sirius::internal_exception);
}

TEST_CASE("decimal sum narrowing - measured values on the 2^63 - 1 boundary",
          "[aggregate][decimal_sum_overflow]")
{
  __int128 const max64 = kMax64;
  CHECK(narrows(narrow_d128({max64})));             // 1 * (2^63 - 1) == limit
  CHECK_FALSE(narrows(narrow_d128({max64, 0})));    // 2 rows * (2^63 - 1) > limit
  CHECK_FALSE(narrows(narrow_d128({max64 + 1})));   // a value beyond 64 bits
  CHECK(narrows(narrow_d128({-max64})));            // magnitude 2^63 - 1
  CHECK_FALSE(narrows(narrow_d128({-max64 - 1})));  // INT64_MIN: magnitude 2^63
  CHECK_FALSE(narrows(narrow_d128({__int128{1} << 100})));
  CHECK_FALSE(narrows(narrow_d128({-(__int128{1} << 100), 1})));
  constexpr int64_t half = kMax64 / 2;
  CHECK(narrows(narrow_d128({half, -half})));               // 2 * (2^62 - 1) < limit
  CHECK_FALSE(narrows(narrow_d128({half + 1, half + 1})));  // 2 * 2^62 = 2^63 > limit
  // TPC-H Q9 profits: four-decimal amounts of a few hundred thousand over many rows.
  CHECK(narrows(narrow_d128({1049999900, -1000000000, 7, 0})));
}

TEST_CASE("decimal sum narrowing - a batch whose SUM could pass 128 bits falls back",
          "[aggregate][decimal_sum_overflow]")
{
  constexpr auto max128 = std::numeric_limits<__int128>::max();
  CHECK_FALSE(narrows(narrow_d128({max128})));                     // 1 row: exact
  CHECK_FALSE(narrows(narrow_d128({max128 / 2, -(max128 / 2)})));  // 2 * (2^126 - 1) < limit
  CHECK_THROWS_AS(narrows(narrow_d128({max128 / 2 + 1, 0})), sirius::not_implemented_exception);
  CHECK_THROWS_AS(narrows(narrow_d128({std::numeric_limits<__int128>::min(), 0})),
                  sirius::not_implemented_exception);
}

TEST_CASE("decimal128 partial sums - a partition task can combine several local batches",
          "[aggregate][decimal_sum_overflow]")
{
  constexpr auto value = __int128{1} << 125;
  auto const combined  = d128({value, value, value, value});
  auto const single    = d128({value});
  auto const check = [](std::vector<cudf::column_view> const& partials, std::size_t max_inputs) {
    sirius::op::require_decimal128_partial_sums_in_range(
      partials, cudf::get_default_stream(), cudf::get_current_device_resource_ref(), max_inputs);
  };
  // With two inputs a key can occur twice in the combined batch, and just once in the
  // singleton. Four contributions of 2^125 would overflow a single key.
  CHECK_NOTHROW(check({combined->view(), single->view()}, 2));
  CHECK_THROWS_AS(check({combined->view(), combined->view()}, 2),
                  sirius::not_implemented_exception);
  CHECK_THROWS_AS(check({combined->view()}, 4), sirius::not_implemented_exception);
  CHECK_THROWS_AS(check({combined->view()}, 0), sirius::not_implemented_exception);
}

TEST_CASE("decimal128 partial sums - the merge falls back unless the total stays below 2^127",
          "[aggregate][decimal_sum_overflow]")
{
  constexpr auto max128 = std::numeric_limits<__int128>::max();
  auto const check      = [](std::vector<cudf::column_view> const& partials) {
    sirius::op::require_decimal128_partial_sums_in_range(
      partials, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  };
  auto const third = d128({max128 / 3});
  auto const small = d128({5, -7});
  CHECK_NOTHROW(check({third->view(), third->view(), third->view()}));  // 3 * floor(max / 3)
  CHECK_NOTHROW(check({third->view(), small->view()}));
  auto const half = d128({max128 / 2 + 1});
  // Each batch fits on its own; the total across batches could not.
  CHECK_NOTHROW(check({half->view()}));
  CHECK_THROWS_AS(check({half->view(), half->view()}), sirius::not_implemented_exception);
  CHECK_THROWS_AS(check({third->view(), third->view(), third->view(), small->view()}),
                  sirius::not_implemented_exception);
  // INT64 partials and empty or all-null columns cannot contribute.
  auto const int64_partials = i64({std::numeric_limits<int64_t>::max()});
  auto const empty          = cudf::make_empty_column(wide_integer_sum_type());
  auto all_null             = d128({std::numeric_limits<__int128>::min()});
  set_all_null(*all_null);
  CHECK_NOTHROW(check({half->view(), int64_partials->view(), empty->view(), all_null->view()}));
  CHECK_NOTHROW(check({empty->view(), all_null->view()}));

  // The one-row slice contributes 2^126. The minimum in the longer batch determines whether
  // the combined bound reaches 2^127. Null rows and unrelated columns must leave it unchanged.
  auto const values      = d128({0, -(__int128{1} << 126)});
  auto const sliced      = cudf::slice(values->view(), {1, 2})[0];
  constexpr auto quarter = __int128{1} << 125;
  auto const fits        = d128({-quarter + 1, 7});
  // The range alone reaches 2^127 for both. Only the second actually reaches it.
  auto const uneven  = d128({-quarter, 7});
  auto const exceeds = d128({-quarter, -quarter});
  CHECK_NOTHROW(check({sliced, all_null->view(), fits->view()}));
  CHECK_NOTHROW(check({sliced, all_null->view(), uneven->view()}));
  CHECK_THROWS_AS(check({sliced, all_null->view(), exceeds->view()}),
                  sirius::not_implemented_exception);
}

TEST_CASE("decimal128 partial sums - partials that met in one column are measured",
          "[aggregate][decimal_sum_overflow]")
{
  constexpr auto max128 = std::numeric_limits<__int128>::max();
  auto const check      = [](std::vector<cudf::column_view> const& partials,
                        std::size_t max_rows_per_key = 0) {
    sirius::op::require_decimal128_partial_sums_in_range(partials,
                                                         cudf::get_default_stream(),
                                                         cudf::get_current_device_resource_ref(),
                                                         max_rows_per_key);
  };
  constexpr auto big   = __int128{1} << 126;
  constexpr auto small = __int128{1} << 64;
  // Two local aggregate batches can each have both keys. Their combined column
  // reaches 2^127 across keys, but a single key has at most two partials.
  constexpr auto quarter = __int128{1} << 125;
  auto const grouped     = d128({quarter, quarter, quarter, quarter});
  CHECK_NOTHROW(check({grouped->view()}, 2));
  CHECK_THROWS_AS(check({grouped->view()}, 4), sirius::not_implemented_exception);

  auto const one_big   = d128({big});
  auto const one_small = d128({small});
  // One partial per batch: 2^126 + 2^64 stays below 2^127.
  CHECK_NOTHROW(check({one_big->view(), one_small->view()}));
  // The same partials in one column, as a PARTITION that hashed both batches in one task leaves
  // them: rows x max |v| is 2^127, the sum of the magnitudes is not.
  auto const both = d128({big, small});
  CHECK_NOTHROW(check({both->view()}));
  auto const mixed_signs = d128({-big, small, -small, 0});
  CHECK_NOTHROW(check({mixed_signs->view(), one_small->view()}));
  // A total that could pass 2^127 still falls back, whatever the signs.
  auto const two_big  = d128({big, big});
  auto const opposite = d128({big, -big});
  CHECK_THROWS_AS(check({two_big->view()}), sirius::not_implemented_exception);
  CHECK_THROWS_AS(check({opposite->view()}), sirius::not_implemented_exception);
  CHECK_THROWS_AS(check({both->view(), both->view()}), sirius::not_implemented_exception);
  auto const near_max = d128({max128 - small, small, 1});
  CHECK_THROWS_AS(check({near_max->view()}), sirius::not_implemented_exception);
  auto const lowest = d128({std::numeric_limits<__int128>::min(), 1});
  CHECK_THROWS_AS(check({lowest->view()}), sirius::not_implemented_exception);
  // The sum of the magnitudes is exact: a total of 2^127 - 1 passes, in one column or over
  // several, and one more falls back.
  auto const at_max = d128({big, big - 1});
  CHECK_NOTHROW(check({at_max->view()}));
  auto const at_max_signed = d128({-big, big - 1});
  CHECK_NOTHROW(check({at_max_signed->view()}));
  auto const rest = d128({big - small - 1});
  CHECK_NOTHROW(check({both->view(), rest->view()}));
  constexpr auto unit      = __int128{10'000'000'000};
  auto const at_max_units  = d128({max128 - unit, unit});
  auto const one_past_max  = d128({max128 - unit, unit, 1});
  auto const one_past_rest = d128({big - small});
  CHECK_NOTHROW(check({at_max_units->view()}));
  CHECK_THROWS_AS(check({one_past_max->view()}), sirius::not_implemented_exception);
  CHECK_THROWS_AS(check({both->view(), one_past_rest->view()}), sirius::not_implemented_exception);
  // NULL partials count for nothing.
  auto with_null = d128({big, big, small});
  set_validity(*with_null, 0b101);
  CHECK_NOTHROW(check({with_null->view()}));
}

TEST_CASE("decimal sum narrowing - nulls, empty input and no candidates",
          "[aggregate][decimal_sum_overflow]")
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();

  // Only nulls: the sum is NULL in every group at any width.
  auto all_null = narrow_d128({__int128{1} << 100});
  all_null->set_null_mask(
    cudf::create_null_mask(all_null->size(), cudf::mask_state::ALL_NULL, stream, mr),
    all_null->size());
  CHECK(narrows(all_null));

  // The huge value is null, so the valid ones decide.
  auto some_null = narrow_d128({__int128{1} << 100, 5, 5});
  some_null->set_null_mask(
    cudf::create_null_mask(some_null->size(), cudf::mask_state::ALL_VALID, stream, mr), 0);
  std::vector<uint32_t> bits{0b110};  // row 0 invalid
  REQUIRE(cudaMemcpy(some_null->mutable_view().null_mask(),
                     bits.data(),
                     sizeof(uint32_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);
  some_null->set_null_count(1);
  CHECK(narrows(some_null));

  CHECK_FALSE(narrows(narrow_d128({})));  // zero rows: nothing to gain
  auto column = narrow_d128({1, 2});
  CHECK(to_narrow({column->view()}, {}).empty());
}

TEST_CASE("decimal sum narrowing - plan-time bounds are decided on the host, the rest measured",
          "[aggregate][decimal_sum_overflow]")
{
  auto const big   = narrow_d128({__int128{1} << 100, 0});
  auto const small = narrow_d128({5, 7});
  auto const ids   = [](std::initializer_list<int> columns) {
    return std::unordered_set<int>(columns);
  };
  // A bound is the planner's promise about the values; the column itself is not read.
  CHECK(to_narrow({big->view()}, {{0, 7}}) == ids({0}));
  CHECK(to_narrow({small->view()}, {{0, static_cast<uint64_t>(kMax64)}}).empty());  // 2 rows
  CHECK(to_narrow({small->view()}, {{0, uint64_t{1} << 63}}).empty());
  // Without a bound the batch is measured.
  CHECK(to_narrow({big->view()}, {{0, std::nullopt}}).empty());
  CHECK(to_narrow({small->view()}, {{0, std::nullopt}}) == ids({0}));
  // One unproven candidate sends its whole column to measurement.
  CHECK(to_narrow({big->view()}, {{0, 7}, {0, std::nullopt}}).empty());
  // Columns are independent.
  CHECK(to_narrow({big->view(), small->view()}, {{0, std::nullopt}, {1, std::nullopt}}) ==
        ids({1}));
}

TEST_CASE("DECIMAL128 SUM and AVG check for overflow when merging partial batches",
          "[aggregate][decimal_sum_overflow]")
{
  using namespace sirius::op;
  using sirius::logical_type;
  using sirius::ast::node;
  using sirius::ast::reference;
  auto const grouped = GENERATE(false, true);
  auto const average = GENERATE(false, true);
  auto const scale   = GENERATE(0, 2);
  CAPTURE(grouped, average, scale);

  auto const decimal = logical_type::make_decimal(38, scale);
  auto const result  = average ? logical_type::make(sirius::type_id::DOUBLE) : decimal;
  auto const id      = average ? sirius::aggregate_id::avg : sirius::aggregate_id::sum;
  std::vector<std::unique_ptr<node>> args;
  args.push_back(std::make_unique<node>(reference{grouped ? 1u : 0u, decimal}));
  duckdb::vector<std::unique_ptr<node>> aggregates;
  aggregates.push_back(
    std::make_unique<node>(sirius::ast::aggregate{id, std::move(args), result, false, {}}));

  std::unique_ptr<sirius_physical_operator> merge;
  if (grouped) {
    auto const key = logical_type::make(sirius::type_id::INTEGER);
    duckdb::vector<std::unique_ptr<node>> groups;
    groups.push_back(std::make_unique<node>(reference{0, key}));
    merge = std::make_unique<sirius_physical_grouped_aggregate_merge>(
      duckdb::vector<logical_type>{key, result}, std::move(aggregates), std::move(groups), 1);
  } else {
    merge = std::make_unique<sirius_physical_ungrouped_aggregate_merge>(
      duckdb::vector<logical_type>{result},
      std::move(aggregates),
      1,
      duckdb::TupleDataValidityType::CAN_HAVE_NULL_VALUES);
  }

  auto const stream  = cudf::get_default_stream();
  auto* space        = sirius::test::operator_utils::get_default_gpu_space();
  auto const type    = cudf::data_type{cudf::type_id::DECIMAL128, -scale};
  auto const partial = [&](__int128_t sum) {
    std::vector<std::unique_ptr<cudf::column>> columns;
    if (grouped) { columns.push_back(i32({1})); }
    columns.push_back(make_column<__int128_t>(type, {sum}));
    if (average) { columns.push_back(i64({1})); }
    return sirius::make_data_batch(cudf::table(std::move(columns)), *space, stream, {});
  };

  // Each one-row batch fits DECIMAL(38, scale), but adding the two unscaled sums exceeds 2^127.
  constexpr __int128_t large =
    __int128_t{9} * 10'000'000'000'000'000'000ULL * 1'000'000'000'000'000'000LL;
  pipelineable_operator_data overflow({partial(large), partial(large)});
  CHECK_THROWS_AS(merge->execute(overflow, stream), sirius::not_implemented_exception);

  pipelineable_operator_data safe({partial(100), partial(150)});
  auto output         = merge->execute(safe, stream);
  auto const& batches = dynamic_cast<pipelineable_operator_data&>(*output).get_data_batches();
  REQUIRE(batches.size() == 1);
  auto const column = sirius::get_cudf_table_view(*batches[0]).column(grouped ? 1 : 0);
  REQUIRE(column.size() == 1);
  REQUIRE(column.null_count() == 0);
  if (average) {
    REQUIRE(column.type().id() == cudf::type_id::FLOAT64);
    CHECK(sirius::test::operator_utils::copy_column_to_host<double>(column, stream)[0] ==
          (scale == 0 ? 125.0 : 1.25));
  } else {
    REQUIRE(column.type() == type);
    CHECK(to_host_128(column)[0] == 250);
  }
}

TEST_CASE("wide integer sum - which aggregates DuckDB accumulates in HUGEINT",
          "[aggregate][wide_integer_sum]")
{
  using sirius::aggregate_id;
  using sirius::logical_type;
  using sirius::type_id;
  for (auto id : {type_id::INTEGER, type_id::BIGINT}) {
    CHECK(is_wide_integer_sum(aggregate_id::sum, logical_type::make(id)));
    CHECK(is_wide_integer_sum(aggregate_id::avg, logical_type::make(id)));
    // DuckDB's statistics proved the total fits in INT64.
    CHECK_FALSE(is_wide_integer_sum(aggregate_id::sum_no_overflow, logical_type::make(id)));
    CHECK_FALSE(is_wide_integer_sum(aggregate_id::min, logical_type::make(id)));
  }
  // Narrow totals cannot leave INT64; HUGEINT is a DECIMAL128 carrier and, like decimals, has its
  // own SUM path.
  for (auto id :
       {type_id::TINYINT, type_id::SMALLINT, type_id::BOOLEAN, type_id::DOUBLE, type_id::HUGEINT}) {
    CHECK_FALSE(is_wide_integer_sum(aggregate_id::sum, logical_type::make(id)));
  }
  CHECK_FALSE(is_wide_integer_sum(aggregate_id::sum, logical_type::make_decimal(18, 2)));
}

TEST_CASE("wide integer sum - INT64 inputs are measured like DECIMAL64",
          "[aggregate][wide_integer_sum]")
{
  CHECK(widens(i64({kMin64})));
  CHECK_FALSE(widens(i64({kMin64 + 1})));
  CHECK_FALSE(widens(i64({kMax64})));
  CHECK(widens(i64({kMax64, 0})));
  // The ClickBench Q03 shape: ten values of 4e18 sum past 2^63 - 1.
  CHECK(widens(i64(std::vector<int64_t>(10, 4000000000000000000))));
  CHECK_FALSE(widens(i64(std::vector<int64_t>(2, 4000000000000000000))));
  CHECK(sirius::op::widened_sum_type(cudf::data_type{cudf::type_id::INT64}) ==
        wide_integer_sum_type());
}

TEST_CASE("wide integer sum - INT64 partials are merged in INT64 only below 2^62 in total",
          "[aggregate][wide_integer_sum]")
{
  constexpr int64_t two_pow_60 = int64_t{1} << 60;
  constexpr int64_t two_pow_61 = int64_t{1} << 61;
  CHECK_FALSE(partials_may_overflow(i64({})));
  CHECK_FALSE(partials_may_overflow(i64({1, -2, 3})));
  CHECK_FALSE(partials_may_overflow(i64({two_pow_61, -two_pow_60})));  // 3 * 2^60 < 2^62
  CHECK(partials_may_overflow(i64({two_pow_61, -two_pow_61})));        // magnitudes reach 2^62
  // Magnitudes count, so a total that cancels to zero is still guarded: its running sum may not.
  CHECK(partials_may_overflow(i64({kMax64, kMin64 + 1})));
  CHECK(partials_may_overflow(i64({kMin64})));
  // Nulls are skipped: an all-null column cannot overflow.
  auto all_null = i64({kMax64, kMax64});
  set_all_null(*all_null);
  CHECK_FALSE(partials_may_overflow(all_null));
  CHECK_THROWS_AS(partials_may_overflow(d64({1})), sirius::internal_exception);
}

TEST_CASE("wide integer sum - a HUGEINT result is finalized to DECIMAL128 with scale 0",
          "[aggregate][wide_integer_sum]")
{
  // INT64 totals, including both extremes, widen exactly.
  auto widened = to_hugeint(i64({kMax64, kMin64, 0}));
  CHECK(widened->type() == wide_integer_sum_type());
  CHECK(to_host_128(widened->view()) == std::vector<__int128_t>{kMax64, kMin64, 0});

  // DECIMAL128 totals past either end pass through untouched.
  auto const past_max = __int128_t{kMax64} + 1;
  auto const past_min = __int128_t{kMin64} - 1;
  auto passed         = to_hugeint(d128({past_max, past_min}));
  CHECK(passed->type() == wide_integer_sum_type());
  CHECK(to_host_128(passed->view()) == std::vector<__int128_t>{past_max, past_min});

  // An all-null INT64 total (an all-null group) widens to an all-null DECIMAL128 column.
  auto all_null = i64({kMax64});
  set_all_null(*all_null);
  auto widened_null = to_hugeint(std::move(all_null));
  CHECK(widened_null->type() == wide_integer_sum_type());
  CHECK(widened_null->null_count() == 1);

  CHECK_THROWS_AS(to_hugeint(i32({1})), sirius::internal_exception);
  CHECK_THROWS_AS(to_hugeint(d64({1})), sirius::internal_exception);
}

namespace {

/// The one value of a one-row DECIMAL128 column, or nullopt if it is NULL.
std::optional<__int128_t> single_value(cudf::column_view const& column)
{
  REQUIRE(column.size() == 1);
  REQUIRE(column.type() == wide_integer_sum_type());
  if (column.null_count() == 1) { return std::nullopt; }
  return sirius::test::operator_utils::copy_column_to_host<__int128_t>(
    column, cudf::get_default_stream())[0];
}

std::optional<__int128_t> sum128(cudf::column_view const& column)
{
  auto result = sirius::op::wide_integer_sum(
    column, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  return single_value(result->view());
}

}  // namespace

TEST_CASE("wide integer sum - one-pass 128-bit reduction of INT64 and INT32",
          "[aggregate][wide_integer_sum]")
{
  // Ten rows of 4e18: the repro's 4e19 total, far past INT64.
  CHECK(sum128(i64(std::vector<int64_t>(10, 4000000000000000000))->view()) ==
        __int128_t{4000000000000000000} * 10);
  // Both extremes, repeated, and a total that cancels.
  CHECK(sum128(i64({kMax64, kMax64, kMax64})->view()) == __int128_t{kMax64} * 3);
  CHECK(sum128(i64({kMin64, kMin64})->view()) == __int128_t{kMin64} * 2);
  CHECK(sum128(i64({kMax64, kMin64, 1})->view()) == 0);

  CHECK(sum128(i32({kMax32, kMax32, kMin32})->view()) == __int128_t{kMax32} * 2 + kMin32);

  // NULL rows are skipped.
  auto some_null = i64({kMax64, kMax64, 5});
  set_validity(*some_null, 0b101);  // row 1 invalid
  CHECK(sum128(some_null->view()) == __int128_t{kMax64} + 5);

  // No valid value: the sum is NULL, as SQL's SUM of nothing.
  CHECK_FALSE(sum128(i64({})->view()).has_value());
  auto all_null = i64({1, 2});
  set_all_null(*all_null);
  CHECK_FALSE(sum128(all_null->view()).has_value());

  // A slice keeps its offset.
  auto column = i64({kMax64, 1, 2, 3});
  auto sliced = cudf::slice(column->view(), {1, 4})[0];
  CHECK(sum128(sliced) == 6);

  CHECK_THROWS_AS(sum128(d64({1})->view()), sirius::internal_exception);
}

namespace {

using sirius::op::aggregate_slot;
using sirius::op::all_slots_plain;
using sirius::op::has_slot;
using sirius::op::plain_slot;

/// Checks the slot queries on lists holding alternative @p I of aggregate_slot, alone and beside a
/// plain slot.
template <std::size_t I>
void check_slot_kind()
{
  using Kind           = std::variant_alternative_t<I, aggregate_slot>;
  constexpr bool plain = std::is_same_v<Kind, plain_slot>;
  INFO("aggregate_slot alternative " << I);
  std::vector<aggregate_slot> const alone{Kind{}};
  CHECK(all_slots_plain(alone) == plain);
  CHECK(has_slot<Kind>(alone));
  CHECK(has_slot<plain_slot>(alone) == plain);
  std::vector<aggregate_slot> const beside_plain{plain_slot{}, Kind{}};
  CHECK(all_slots_plain(beside_plain) == plain);
  CHECK(has_slot<Kind>(beside_plain));
}

using sirius::op::combine_int64_halves;
using sirius::op::split_int64_halves;

/// Splits @p column and recombines the halves row by row, which must reproduce each value.
std::unique_ptr<cudf::column> split_and_combine(cudf::column_view const& column)
{
  auto [high, low] =
    split_int64_halves(column, cudf::get_default_stream(), cudf::get_current_device_resource_ref());
  REQUIRE(high->type().id() == cudf::type_id::INT64);
  REQUIRE(low->type().id() == cudf::type_id::INT64);
  return combine_int64_halves(
    high->view(), low->view(), cudf::get_default_stream(), cudf::get_current_device_resource_ref());
}

/// Per INT32 key, the exact 128-bit sum of @p values computed as the grouped aggregate does: an
/// INT64 cuDF hash groupby SUM of each half, then combine_int64_halves. Ordered by key.
std::map<int32_t, std::optional<__int128_t>> grouped_split_sums(cudf::column_view const& keys,
                                                                cudf::column_view const& values)
{
  auto const stream = cudf::get_default_stream();
  auto const mr     = cudf::get_current_device_resource_ref();
  auto [high, low]  = split_int64_halves(values, stream, mr);
  std::vector<cudf::groupby::aggregation_request> requests(2);
  requests[0].values = high->view();
  requests[0].aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  requests[1].values = low->view();
  requests[1].aggregations.push_back(cudf::make_sum_aggregation<cudf::groupby_aggregation>());
  cudf::groupby::groupby groupby(cudf::table_view({keys}));
  auto [group_keys, results] = groupby.aggregate(requests, stream, mr);
  auto sums =
    combine_int64_halves(results[0].results[0]->view(), results[1].results[0]->view(), stream, mr);
  REQUIRE(sums->type() == wide_integer_sum_type());
  auto const key_host =
    sirius::test::operator_utils::copy_column_to_host<int32_t>(group_keys->get_column(0), stream);
  auto const sum_host = to_host_128(sums->view());
  auto const valid    = sirius::test::operator_utils::copy_validity_to_host(sums->view());
  std::map<int32_t, std::optional<__int128_t>> out;
  for (cudf::size_type i = 0; i < sums->size(); ++i) {
    out[key_host[i]] = valid[i] ? std::optional{sum_host[i]} : std::nullopt;
  }
  return out;
}

}  // namespace

TEST_CASE("aggregate slots - an empty list is all plain and holds no kind", "[aggregate][distinct]")
{
  std::vector<aggregate_slot> const none;
  CHECK(all_slots_plain(none));
  CHECK_FALSE(has_slot<plain_slot>(none));
  CHECK_FALSE(has_slot<sirius::op::first_slot>(none));
}

TEST_CASE("aggregate slots - a list of plain slots is all plain", "[aggregate][distinct]")
{
  std::vector<aggregate_slot> const plain{plain_slot{.partial_idx = 0},
                                          plain_slot{.partial_idx = 1}};
  CHECK(all_slots_plain(plain));
  CHECK(has_slot<plain_slot>(plain));
  CHECK_FALSE(has_slot<sirius::op::avg_slot>(plain));
  CHECK_FALSE(has_slot<sirius::op::count_distinct_slot>(plain));
  CHECK_FALSE(has_slot<sirius::op::stddev_samp_slot>(plain));
  CHECK_FALSE(has_slot<sirius::op::first_slot>(plain));
}

TEST_CASE("aggregate slots - every kind but plain_slot makes a list non-plain",
          "[aggregate][distinct]")
{
  // Covers every alternative, so a kind added to aggregate_slot later is checked here too.
  []<std::size_t... I>(std::index_sequence<I...>) {
    (check_slot_kind<I>(), ...);
  }(std::make_index_sequence<std::variant_size_v<aggregate_slot>>{});
}

TEST_CASE("aggregate slots - the wide integer SUM mask marks plain and AVG SUM entries",
          "[aggregate][wide_integer_sum]")
{
  std::vector<aggregate_slot> const slots{
    plain_slot{.partial_idx = 0},
    plain_slot{.partial_idx = 1, .is_wide_integer_sum = true},
    sirius::op::first_slot{.input_idx = 3, .carried_idx = 0},
    sirius::op::avg_slot{.sum_idx = 2, .is_wide_integer_sum = true},
    sirius::op::avg_slot{.sum_idx = 4}};
  CHECK(sirius::op::wide_integer_sum_mask(slots, 6) ==
        std::vector<bool>{false, true, true, false, false, false});
}

TEST_CASE("wide integer sum - INT64 halves recombine to every value exactly",
          "[aggregate][wide_integer_sum]")
{
  auto column = i64({0, 1, -1, kMax64, kMin64, 0xFFFFFFFFLL, -0x100000000LL, 0x123456789ABCDEFLL});
  auto result = split_and_combine(column->view());
  CHECK(to_host_128(result->view()) ==
        std::vector<__int128_t>{
          0, 1, -1, kMax64, kMin64, 0xFFFFFFFFLL, -0x100000000LL, 0x123456789ABCDEFLL});

  // NULL rows stay NULL, and a slice keeps its offset.
  auto some_null = i64({kMax64, kMin64, 7});
  set_validity(*some_null, 0b101);  // row 1 invalid
  auto with_null = split_and_combine(some_null->view());
  CHECK(with_null->null_count() == 1);
  CHECK(sirius::test::operator_utils::copy_validity_to_host(with_null->view()) ==
        std::vector<bool>{true, false, true});
  auto const sliced = cudf::slice(column->view(), {3, 5})[0];
  CHECK(to_host_128(split_and_combine(sliced)->view()) == std::vector<__int128_t>{kMax64, kMin64});

  CHECK(split_and_combine(i64({})->view())->size() == 0);
  CHECK_THROWS_AS(split_and_combine(i32({1})->view()), sirius::internal_exception);
  CHECK_THROWS_AS(combine_int64_halves(i64({1})->view(),
                                       i64({1, 2})->view(),
                                       cudf::get_default_stream(),
                                       cudf::get_current_device_resource_ref()),
                  sirius::internal_exception);
}

TEST_CASE("wide integer sum - grouped sums of the halves are exact past INT64",
          "[aggregate][wide_integer_sum]")
{
  // Two groups with many INT64 extremes each: every group's total leaves INT64.
  std::vector<int32_t> keys;
  std::vector<int64_t> values;
  for (int i = 0; i < 1000; ++i) {
    keys.push_back(0);
    values.push_back(kMax64);
    keys.push_back(1);
    values.push_back(kMin64);
  }
  // A third group of mixed signs whose total cancels to a small value.
  for (int64_t v : {kMax64, kMin64, int64_t{5}}) {
    keys.push_back(2);
    values.push_back(v);
  }
  auto key_column   = i32(keys);
  auto value_column = i64(values);
  CHECK(grouped_split_sums(key_column->view(), value_column->view()) ==
        std::map<int32_t, std::optional<__int128_t>>{
          {0, __int128_t{kMax64} * 1000}, {1, __int128_t{kMin64} * 1000}, {2, __int128_t{4}}});

  // A group whose values are all NULL sums to NULL, as SQL's SUM of nothing.
  auto null_keys   = i32({0, 0, 1});
  auto null_values = i64({kMax64, kMax64, 3});
  set_validity(*null_values, 0b011);  // row 2 (the only row of group 1) invalid
  CHECK(
    grouped_split_sums(null_keys->view(), null_values->view()) ==
    std::map<int32_t, std::optional<__int128_t>>{{0, __int128_t{kMax64} * 2}, {1, std::nullopt}});
}

namespace {

/// Groups -> SUM of a local grouped aggregate over (INT32 key, INT64 value), with the wide integer
/// SUM split into halves or not. Also returns the result column's type and the group count.
struct local_sum_result {
  std::map<int32_t, __int128_t> sums;
  cudf::data_type type;
  cudf::size_type num_groups;
};

local_sum_result local_wide_sum(std::vector<int32_t> const& keys,
                                std::vector<int64_t> const& values,
                                bool split)
{
  auto* space       = sirius::test::operator_utils::get_default_gpu_space();
  auto const stream = cudf::get_default_stream();
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(i32(keys));
  columns.push_back(i64(values));
  auto batch = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                       *space,
                                       stream,
                                       sirius::telemetry::batch_telemetry_info{});
  cudf::size_type num_groups = -1;
  auto out        = sirius::op::gpu_aggregate_impl::local_grouped_aggregate(batch->to_read_only(),
                                                                            {0},
                                                                            {cudf::aggregation::Kind::SUM},
                                                                            {1},
                                                                            {},
                                                                            {},
                                                                            {},
                                                                     stream,
                                                                     *space,
                                                                            {},
                                                                            {},
                                                                            {true},
                                                                     split,
                                                                     &num_groups);
  auto const view = sirius::get_cudf_table_view(*out);
  auto const key_host =
    sirius::test::operator_utils::copy_column_to_host<int32_t>(view.column(0), stream);
  std::vector<__int128_t> sum_host;
  if (view.column(1).type() == wide_integer_sum_type()) {
    sum_host = to_host_128(view.column(1));
  } else {
    for (auto v :
         sirius::test::operator_utils::copy_column_to_host<int64_t>(view.column(1), stream)) {
      sum_host.push_back(v);
    }
  }
  local_sum_result result{{}, view.column(1).type(), num_groups};
  for (std::size_t i = 0; i < key_host.size(); ++i) {
    result.sums[key_host[i]] = sum_host[i];
  }
  return result;
}

}  // namespace

TEST_CASE(
  "wide integer sum - a grouped aggregate gives the same exact sums with or without the "
  "split",
  "[aggregate][wide_integer_sum]")
{
  // Values that make this batch able to overflow INT64, so the SUM is widened either way.
  std::vector<int32_t> keys;
  std::vector<int64_t> values;
  for (int i = 0; i < 100; ++i) {
    keys.push_back(i % 2);
    values.push_back(i % 2 == 0 ? kMax64 : kMin64);
  }
  auto const expected =
    std::map<int32_t, __int128_t>{{0, __int128_t{kMax64} * 50}, {1, __int128_t{kMin64} * 50}};
  for (bool split : {false, true}) {
    auto const result = local_wide_sum(keys, values, split);
    CHECK(result.type == wide_integer_sum_type());
    CHECK(result.num_groups == 2);
    CHECK(result.sums == expected);
  }

  // Small values: the batch provably fits INT64, so neither path widens.
  for (bool split : {false, true}) {
    auto const result = local_wide_sum({0, 1, 0}, {5, 7, -2}, split);
    CHECK(result.type.id() == cudf::type_id::INT64);
    CHECK(result.sums == std::map<int32_t, __int128_t>{{0, 3}, {1, 7}});
  }
}
