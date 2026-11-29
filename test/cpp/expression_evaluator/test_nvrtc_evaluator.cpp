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
 * @file test_nvrtc_evaluator.cpp
 * @brief `NVRTC_JIT` evaluation through the ProjectSink and FilterSink kernels: every fixed-width
 * type, Carrier Restoration, sliced and empty inputs, tile and warp boundaries, and reuse of
 * compiled kernels.
 */

// test
#include "ast_test_support.hpp"

#include <catch.hpp>
#include <utils/cudf_column_builders.hpp>
#include <utils/expression_evaluator_test_utils.hpp>

// sirius
#include "codegen/jit/kernel_cache.hpp"

#include <cucascade/cudf/gpu_data_representation.hpp>
#include <expression/ast/case_expr.hpp>
#include <expression/ast/comparison.hpp>
#include <expression/ast/conjunction.hpp>
#include <expression/ast/constant.hpp>
#include <expression/ast/node.hpp>
#include <expression/ast/unary_op.hpp>
#include <expression/function_id.hpp>
#include <expression/value.hpp>
#include <expression_evaluator/expression_evaluator.hpp>
#include <helper/logical_type.hpp>
#include <sirius/exception.hpp>

// cudf, etc.
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda_runtime_api.h>

// standard library
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

using namespace sirius::expr_test;
using sirius::logical_type;
using sirius::type_id;
using sirius::test::make_bulk_column;
using sirius::test::make_bulk_strings;

TEST_CASE("expression_evaluator_strategy - nvrtc_jit round-trip",
          "[expression_evaluator][nvrtc_jit]")
{
  sirius::expression_evaluator_strategy parsed{};
  REQUIRE(sirius::string_to_strategy("nvrtc_jit", parsed));
  CHECK(parsed == sirius::expression_evaluator_strategy::NVRTC_JIT);
  CHECK(sirius::strategy_to_string(sirius::expression_evaluator_strategy::NVRTC_JIT) ==
        "nvrtc_jit");
}

TEST_CASE("nvrtc_jit - Carrier Restoration inline in registers without temporary cast columns",
          "[expression_evaluator][nvrtc_jit][compressed_materialization]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  // Column 0: INT16 physical carrier with BIGINT logical type
  std::vector<int16_t> int16_vals = {-32000, -1, 0, 42, 32000};
  auto col0                       = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT16}, 5, cudf::mask_state::UNALLOCATED, stream, mr);
  REQUIRE(cudaMemcpy(col0->mutable_view().data<int16_t>(),
                     int16_vals.data(),
                     int16_vals.size() * sizeof(int16_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);

  // Column 1: DECIMAL32(scale=-2) physical carrier with DECIMAL(15, 2) (DECIMAL64) logical type
  std::vector<int32_t> dec32_vals = {-99999, 0, 12345, 500, -1};
  auto col1                       = cudf::make_fixed_point_column(
    cudf::data_type{cudf::type_id::DECIMAL32, -2}, 5, cudf::mask_state::ALL_VALID, stream, mr);
  REQUIRE(cudaMemcpy(col1->mutable_view().data<int32_t>(),
                     dec32_vals.data(),
                     dec32_vals.size() * sizeof(int32_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);
  cudf::set_null_mask(col1->mutable_view().null_mask(), 2, 3, false, stream);
  col1->set_null_count(1);

  // Column 2: INT16 physical carrier with DATE (TIMESTAMP_DAYS) logical type
  std::vector<int16_t> date_vals = {-1000, 0, 18000, 19500, 20000};
  auto col2                      = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT16}, 5, cudf::mask_state::UNALLOCATED, stream, mr);
  REQUIRE(cudaMemcpy(col2->mutable_view().data<int16_t>(),
                     date_vals.data(),
                     date_vals.size() * sizeof(int16_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);

  cudf::table_view tv{{col0->view(), col1->view(), col2->view()}};

  auto const bigint_type = logical_type::make(type_id::BIGINT);
  auto const dec64_type  = logical_type::make_decimal(15, 2);
  auto const date_type   = logical_type::make(type_id::DATE);

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  exprs.push_back(make_ref_typed(0, bigint_type));
  exprs.push_back(make_ref_typed(1, dec64_type));
  exprs.push_back(make_ref_typed(2, date_type));
  // Reference column 0 a second time to verify deduplication in TranslationContext
  exprs.push_back(make_ref_typed(0, bigint_type));

  exp_executor mat_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
  auto mat_out = mat_exec.evaluate(tv);
  REQUIRE(mat_out != nullptr);
  CHECK(mat_exec.restored_reference_cast_count_for_testing() == 3);

  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto jit_out = jit_exec.evaluate(tv);
  REQUIRE(jit_out != nullptr);
  CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);

  REQUIRE(jit_out->num_columns() == 4);
  CHECK(jit_out->view().column(0).type() == cudf::data_type{cudf::type_id::INT64});
  CHECK(jit_out->view().column(1).type() == cudf::data_type{cudf::type_id::DECIMAL64, -2});
  CHECK(jit_out->view().column(2).type() == cudf::data_type{cudf::type_id::TIMESTAMP_DAYS});
  CHECK(jit_out->view().column(3).type() == cudf::data_type{cudf::type_id::INT64});

  CHECK(copy_column_to_host<int64_t>(jit_out->view().column(0)) ==
        copy_column_to_host<int64_t>(mat_out->view().column(0)));
  CHECK(copy_column_to_host<int64_t>(jit_out->view().column(3)) ==
        copy_column_to_host<int64_t>(mat_out->view().column(3)));
  CHECK(jit_out->view().column(0).null_count() == 0);
  CHECK(!jit_out->view().column(0).nullable());

  CHECK(jit_out->view().column(1).null_count() == 1);
  CHECK(copy_valids_to_host(jit_out->view().column(1)) ==
        copy_valids_to_host(mat_out->view().column(1)));
  auto const jit_dec = copy_column_to_host<int64_t>(jit_out->view().column(1));
  auto const mat_dec = copy_column_to_host<int64_t>(mat_out->view().column(1));
  auto const valids  = copy_valids_to_host(jit_out->view().column(1));
  for (std::size_t i = 0; i < valids.size(); ++i) {
    if (valids[i]) { CHECK(jit_dec[i] == mat_dec[i]); }
  }

  CHECK(copy_column_to_host<int32_t>(jit_out->view().column(2)) ==
        copy_column_to_host<int32_t>(mat_out->view().column(2)));
}

TEST_CASE("nvrtc_jit - ProjectSink evaluates references and constants across all fixed-width types",
          "[expression_evaluator][nvrtc_jit]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  constexpr cudf::size_type n_rows = 73;  // non-multiple of 32 (3 warps: 32, 32, 9)

  auto make_col = [&]<typename Rep>(cudf::data_type dt,
                                    Rep base_val,
                                    bool with_nulls) -> std::unique_ptr<cudf::column> {
    std::vector<Rep> vals(n_rows);
    for (cudf::size_type i = 0; i < n_rows; ++i) {
      if constexpr (std::is_same_v<Rep, bool>) {
        vals[i] = ((i % 3) != 0);
      } else {
        vals[i] = static_cast<Rep>(base_val + static_cast<Rep>(i));
      }
    }
    rmm::device_buffer mask{0, stream, mr};
    cudf::size_type null_count = 0;
    if (with_nulls) {
      mask         = cudf::create_null_mask(n_rows, cudf::mask_state::ALL_VALID, stream, mr);
      auto* mask_p = static_cast<cudf::bitmask_type*>(mask.data());
      for (cudf::size_type i = 0; i < n_rows; ++i) {
        if ((i % 5) == 2 || i == 0 || i == n_rows - 1) {
          cudf::set_null_mask(mask_p, i, i + 1, false, stream);
          ++null_count;
        }
      }
    }
    std::unique_ptr<cudf::column> col;
    if (cudf::is_numeric(dt) || cudf::is_boolean(dt)) {
      if (with_nulls) {
        col = cudf::make_numeric_column(dt, n_rows, std::move(mask), null_count, stream, mr);
      } else {
        col = cudf::make_numeric_column(dt, n_rows, cudf::mask_state::UNALLOCATED, stream, mr);
      }
    } else if (cudf::is_timestamp(dt)) {
      if (with_nulls) {
        col = cudf::make_timestamp_column(dt, n_rows, std::move(mask), null_count, stream, mr);
      } else {
        col = cudf::make_timestamp_column(dt, n_rows, cudf::mask_state::UNALLOCATED, stream, mr);
      }
    } else {
      if (with_nulls) {
        col = cudf::make_fixed_point_column(dt, n_rows, std::move(mask), null_count, stream, mr);
      } else {
        col = cudf::make_fixed_point_column(dt, n_rows, cudf::mask_state::UNALLOCATED, stream, mr);
      }
    }
    if constexpr (std::is_same_v<Rep, bool>) {
      std::vector<std::uint8_t> bytes(n_rows);
      for (cudf::size_type i = 0; i < n_rows; ++i) {
        bytes[i] = vals[i] ? 1U : 0U;
      }
      REQUIRE(cudaMemcpy(col->mutable_view().data<bool>(),
                         bytes.data(),
                         n_rows * sizeof(std::uint8_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);
    } else {
      REQUIRE(cudaMemcpy(col->mutable_view().data<Rep>(),
                         vals.data(),
                         n_rows * sizeof(Rep),
                         cudaMemcpyHostToDevice) == cudaSuccess);
    }
    return col;
  };

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(
    make_col.template operator()<std::int8_t>(cudf::data_type{cudf::type_id::INT8}, -20, true));
  cols.push_back(make_col.template operator()<std::int16_t>(
    cudf::data_type{cudf::type_id::INT16}, -1000, false));
  cols.push_back(make_col.template operator()<std::int32_t>(
    cudf::data_type{cudf::type_id::INT32}, -50000, true));
  cols.push_back(make_col.template operator()<std::int64_t>(
    cudf::data_type{cudf::type_id::INT64}, -1000000LL, false));
  cols.push_back(
    make_col.template operator()<std::uint8_t>(cudf::data_type{cudf::type_id::UINT8}, 10U, false));
  cols.push_back(make_col.template operator()<std::uint16_t>(
    cudf::data_type{cudf::type_id::UINT16}, 500U, true));
  cols.push_back(make_col.template operator()<std::uint32_t>(
    cudf::data_type{cudf::type_id::UINT32}, 10000U, false));
  cols.push_back(make_col.template operator()<std::uint64_t>(
    cudf::data_type{cudf::type_id::UINT64}, 999999ULL, true));
  cols.push_back(
    make_col.template operator()<float>(cudf::data_type{cudf::type_id::FLOAT32}, -12.5f, true));
  cols.push_back(
    make_col.template operator()<double>(cudf::data_type{cudf::type_id::FLOAT64}, 1024.125, false));
  cols.push_back(
    make_col.template operator()<bool>(cudf::data_type{cudf::type_id::BOOL8}, true, true));
  cols.push_back(make_col.template operator()<std::int32_t>(
    cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, 18000, true));
  cols.push_back(make_col.template operator()<std::int64_t>(
    cudf::data_type{cudf::type_id::TIMESTAMP_SECONDS}, 1700000000LL, false));
  cols.push_back(make_col.template operator()<std::int64_t>(
    cudf::data_type{cudf::type_id::TIMESTAMP_MILLISECONDS}, 1700000000000LL, true));
  cols.push_back(make_col.template operator()<std::int64_t>(
    cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, 1700000000000000LL, false));
  cols.push_back(make_col.template operator()<std::int64_t>(
    cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS}, 1700000000000000000LL, true));
  cols.push_back(make_col.template operator()<std::int32_t>(
    cudf::data_type{cudf::type_id::DECIMAL32, -2}, -12345, true));
  cols.push_back(make_col.template operator()<std::int64_t>(
    cudf::data_type{cudf::type_id::DECIMAL64, -4}, 987654321LL, false));
  cols.push_back(
    make_col.template operator()<__int128_t>(cudf::data_type{cudf::type_id::DECIMAL128, -6},
                                             (static_cast<__int128_t>(123456789LL) << 40) + 42,
                                             true));

  std::vector<cudf::column_view> col_views;
  for (auto const& c : cols) {
    col_views.push_back(c->view());
  }
  cudf::table_view tv{col_views};

  // Build a multi-expression projection covering all 19 references, all 19 non-null constants,
  // and typed NULL constants.
  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  for (std::uint32_t i = 0; i < cols.size(); ++i) {
    exprs.push_back(make_ref(i));
  }

  // Non-null constants for all 19 types:
  exprs.push_back(std::make_unique<ast_node>(
    sirius::ast::constant{sirius::value{std::int8_t{-42}}, logical_type::make(type_id::TINYINT)}));
  exprs.push_back(std::make_unique<ast_node>(sirius::ast::constant{
    sirius::value{std::int16_t{-12345}}, logical_type::make(type_id::SMALLINT)}));
  exprs.push_back(make_int_const(12345678));
  exprs.push_back(make_bigint_const(-9876543210123LL));
  exprs.push_back(std::make_unique<ast_node>(sirius::ast::constant{
    sirius::value{std::uint8_t{200}}, logical_type::make(type_id::UTINYINT)}));
  exprs.push_back(std::make_unique<ast_node>(sirius::ast::constant{
    sirius::value{std::uint16_t{60000}}, logical_type::make(type_id::USMALLINT)}));
  exprs.push_back(std::make_unique<ast_node>(sirius::ast::constant{
    sirius::value{std::uint32_t{3000000000U}}, logical_type::make(type_id::UINTEGER)}));
  exprs.push_back(std::make_unique<ast_node>(sirius::ast::constant{
    sirius::value{std::uint64_t{1234567890123456789ULL}}, logical_type::make(type_id::UBIGINT)}));
  exprs.push_back(std::make_unique<ast_node>(
    sirius::ast::constant{sirius::value{float{3.25f}}, logical_type::make(type_id::FLOAT)}));
  exprs.push_back(make_double_const(-99.875));
  exprs.push_back(std::make_unique<ast_node>(
    sirius::ast::constant{sirius::value{true}, logical_type::make(type_id::BOOLEAN)}));
  exprs.push_back(make_date_const(19723));
  exprs.push_back(std::make_unique<ast_node>(
    sirius::ast::constant{sirius::value{sirius::timestamp_sec_value{1700000123LL}},
                          logical_type::make(type_id::TIMESTAMP_SEC)}));
  exprs.push_back(std::make_unique<ast_node>(
    sirius::ast::constant{sirius::value{sirius::timestamp_ms_value{1700000123456LL}},
                          logical_type::make(type_id::TIMESTAMP_MS)}));
  exprs.push_back(std::make_unique<ast_node>(
    sirius::ast::constant{sirius::value{sirius::timestamp_us_value{1700000123456789LL}},
                          logical_type::make(type_id::TIMESTAMP)}));
  exprs.push_back(std::make_unique<ast_node>(
    sirius::ast::constant{sirius::value{sirius::timestamp_ns_value{1700000123456789123LL}},
                          logical_type::make(type_id::TIMESTAMP_NS)}));
  exprs.push_back(make_dec32_const(-54321, 9, 2));
  exprs.push_back(make_dec64_const(1234567890123LL, 18, 4));
  exprs.push_back(make_dec128_const((static_cast<__int128_t>(-42) << 64) | 999999ULL, 38, 6));

  // Typed NULL constants:
  exprs.push_back(make_null_const(logical_type::make(type_id::INTEGER)));
  exprs.push_back(make_null_const(logical_type::make(type_id::BOOLEAN)));
  exprs.push_back(make_null_const(logical_type::make(type_id::DATE)));
  exprs.push_back(make_null_const(logical_type::make(type_id::TIMESTAMP)));
  exprs.push_back(make_null_const(logical_type::make_decimal(18, 4)));
  exprs.push_back(make_null_const(logical_type::make_decimal(38, 6)));

  exp_executor mat_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
  auto mat_out = mat_exec.evaluate(tv);
  REQUIRE(mat_out != nullptr);

  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto jit_out = jit_exec.evaluate(tv);
  REQUIRE(jit_out != nullptr);

  REQUIRE(jit_out->num_columns() == mat_out->num_columns());
  REQUIRE(jit_out->num_rows() == n_rows);

  for (cudf::size_type c = 0; c < jit_out->num_columns(); ++c) {
    CAPTURE(c);
    auto const jcol = jit_out->view().column(c);
    auto const mcol = mat_out->view().column(c);
    REQUIRE(jcol.type() == mcol.type());
    REQUIRE(jcol.null_count() == mcol.null_count());
    auto const jvalids = copy_valids_to_host(jcol);
    auto const mvalids = copy_valids_to_host(mcol);
    REQUIRE(jvalids == mvalids);

    auto const elem_size = cudf::size_of(jcol.type());
    std::vector<std::uint8_t> jbytes(n_rows * elem_size);
    std::vector<std::uint8_t> mbytes(n_rows * elem_size);
    REQUIRE(cudaMemcpy(jbytes.data(),
                       jcol.head<std::uint8_t>() + jcol.offset() * elem_size,
                       jbytes.size(),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    REQUIRE(cudaMemcpy(mbytes.data(),
                       mcol.head<std::uint8_t>() + mcol.offset() * elem_size,
                       mbytes.size(),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    for (cudf::size_type r = 0; r < n_rows; ++r) {
      if (jvalids[r]) {
        CHECK(std::memcmp(
                jbytes.data() + r * elem_size, mbytes.data() + r * elem_size, elem_size) == 0);
      }
    }
  }
}

TEST_CASE("nvrtc_jit - sliced input column_views with non-zero offset and 0-row batches",
          "[expression_evaluator][nvrtc_jit]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  constexpr cudf::size_type full_rows = 110;
  std::vector<std::int64_t> values(full_rows);
  std::vector<bool> valids(full_rows);
  for (cudf::size_type i = 0; i < full_rows; ++i) {
    values[i] = static_cast<std::int64_t>(i * 100 - 500);
    valids[i] = ((i % 4) != 1);
  }

  auto mask   = cudf::create_null_mask(full_rows, cudf::mask_state::ALL_VALID, stream, mr);
  auto* maskp = static_cast<cudf::bitmask_type*>(mask.data());
  cudf::size_type null_count = 0;
  for (cudf::size_type i = 0; i < full_rows; ++i) {
    if (!valids[i]) {
      cudf::set_null_mask(maskp, i, i + 1, false, stream);
      ++null_count;
    }
  }
  auto col = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT64}, full_rows, std::move(mask), null_count, stream, mr);
  REQUIRE(cudaMemcpy(col->mutable_view().data<std::int64_t>(),
                     values.data(),
                     full_rows * sizeof(std::int64_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  exprs.push_back(make_ref_typed(0, logical_type::make(type_id::BIGINT)));
  exprs.push_back(make_int_const(77));
  exprs.push_back(make_null_const(logical_type::make(type_id::BIGINT)));

  exp_executor mat_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

  SECTION("non-zero unaligned slice offset (offset 7, length 70)")
  {
    auto slices = cudf::slice(col->view(), {7, 77}, stream);
    REQUIRE(slices.size() == 1);
    REQUIRE(slices[0].offset() == 7);
    REQUIRE(slices[0].size() == 70);

    cudf::table_view sliced_tv{{slices[0]}};
    auto mat_out = mat_exec.evaluate(sliced_tv);
    auto jit_out = jit_exec.evaluate(sliced_tv);
    REQUIRE(mat_out != nullptr);
    REQUIRE(jit_out != nullptr);
    REQUIRE(jit_out->num_rows() == 70);

    for (cudf::size_type c = 0; c < 3; ++c) {
      auto const jcol = jit_out->view().column(c);
      auto const mcol = mat_out->view().column(c);
      CHECK(jcol.null_count() == mcol.null_count());
      CHECK(copy_valids_to_host(jcol) == copy_valids_to_host(mcol));
    }

    auto const jvals  = copy_column_to_host<std::int64_t>(jit_out->view().column(0));
    auto const mvals  = copy_column_to_host<std::int64_t>(mat_out->view().column(0));
    auto const jvalid = copy_valids_to_host(jit_out->view().column(0));
    for (std::size_t i = 0; i < jvals.size(); ++i) {
      if (jvalid[i]) { CHECK(jvals[i] == mvals[i]); }
    }
    CHECK(copy_column_to_host<std::int32_t>(jit_out->view().column(1)) ==
          copy_column_to_host<std::int32_t>(mat_out->view().column(1)));
    CHECK(jit_out->view().column(2).null_count() == 70);
  }

  SECTION("0-row empty batch")
  {
    auto slices = cudf::slice(col->view(), {15, 15}, stream);
    REQUIRE(slices.size() == 1);
    REQUIRE(slices[0].size() == 0);

    cudf::table_view empty_tv{{slices[0]}};
    auto jit_out = jit_exec.evaluate(empty_tv);
    REQUIRE(jit_out != nullptr);
    CHECK(jit_out->num_rows() == 0);
    REQUIRE(jit_out->num_columns() == 3);
    CHECK(jit_out->view().column(0).type() == cudf::data_type{cudf::type_id::INT64});
    CHECK(jit_out->view().column(1).type() == cudf::data_type{cudf::type_id::INT32});
    CHECK(jit_out->view().column(2).type() == cudf::data_type{cudf::type_id::INT64});
  }
}

TEST_CASE("nvrtc_jit - changing scalar constant values reuses cached compiled kernel",
          "[expression_evaluator][nvrtc_jit]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto in = make_int32_input(*space);

  auto eval_with_constants = [&](std::int32_t c1, std::int64_t c2, bool c2_null) {
    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    exprs.push_back(make_ref_typed(0, logical_type::make(type_id::INTEGER)));
    exprs.push_back(make_int_const(c1));
    if (c2_null) {
      exprs.push_back(make_null_const(logical_type::make(type_id::BIGINT)));
    } else {
      exprs.push_back(make_bigint_const(c2));
    }
    exp_executor exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    return exec.evaluate(in.view);
  };

  auto out1 = eval_with_constants(10, 1000LL, false);
  REQUIRE(out1 != nullptr);
  auto const cache_size_after_first = codegen::jit::KernelCache::instance().size();
  CHECK(cache_size_after_first >= 1);

  auto out2 = eval_with_constants(999, -5555555555LL, false);
  REQUIRE(out2 != nullptr);
  CHECK(codegen::jit::KernelCache::instance().size() == cache_size_after_first);

  // A constant's NULL-ness is baked into the kernel source (it decides the output's static
  // nullability), so switching a constant to NULL compiles one more variant; its value does not.
  auto out3 = eval_with_constants(-42, 0LL, true);
  REQUIRE(out3 != nullptr);
  CHECK(codegen::jit::KernelCache::instance().size() == cache_size_after_first + 1);
  auto out4 = eval_with_constants(7, 0LL, true);
  REQUIRE(out4 != nullptr);
  CHECK(codegen::jit::KernelCache::instance().size() == cache_size_after_first + 1);

  CHECK(copy_column_to_host<std::int32_t>(out1->view().column(1))[0] == 10);
  CHECK(copy_column_to_host<std::int32_t>(out2->view().column(1))[0] == 999);
  CHECK(copy_column_to_host<std::int32_t>(out3->view().column(1))[0] == -42);
  CHECK(out1->view().column(2).null_count() == 0);
  CHECK(out2->view().column(2).null_count() == 0);
  CHECK(out3->view().column(2).null_count() == in.view.num_rows());
}

TEST_CASE("nvrtc_jit - FilterSink select and select_with_survivors across selectivities and blocks",
          "[expression_evaluator][nvrtc_jit][ticket12]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t     = logical_type::make(type_id::INTEGER);
  auto const bigint_t  = logical_type::make(type_id::BIGINT);
  auto const varchar_t = logical_type::make(type_id::VARCHAR);

  auto make_str_col = [&](std::vector<std::string> const& strs, std::vector<bool> const& valids) {
    std::vector<std::unique_ptr<cudf::column>> rows;
    std::vector<cudf::column_view> views;
    rows.reserve(strs.size());
    views.reserve(strs.size());
    for (std::size_t i = 0; i < strs.size(); ++i) {
      cudf::string_scalar sc(strs[i], valids[i], stream, mr);
      rows.push_back(cudf::make_column_from_scalar(sc, 1, stream, mr));
      views.push_back(rows.back()->view());
    }
    return cudf::concatenate(views, stream, mr);
  };

  auto check_column_matches = [&](cudf::column_view jcol, cudf::column_view mcol) {
    REQUIRE(jcol.type() == mcol.type());
    REQUIRE(jcol.size() == mcol.size());
    CHECK(jcol.null_count() == mcol.null_count());
    auto const jv = copy_valids_to_host(jcol);
    auto const mv = copy_valids_to_host(mcol);
    REQUIRE(jv == mv);
    if (jcol.type().id() == cudf::type_id::INT32) {
      auto const jd = copy_column_to_host<std::int32_t>(jcol);
      auto const md = copy_column_to_host<std::int32_t>(mcol);
      for (std::size_t r = 0; r < jd.size(); ++r) {
        if (jv[r]) { CHECK(jd[r] == md[r]); }
      }
    } else if (jcol.type().id() == cudf::type_id::INT64) {
      auto const jd = copy_column_to_host<std::int64_t>(jcol);
      auto const md = copy_column_to_host<std::int64_t>(mcol);
      for (std::size_t r = 0; r < jd.size(); ++r) {
        if (jv[r]) { CHECK(jd[r] == md[r]); }
      }
    } else if (jcol.type().id() == cudf::type_id::INT16) {
      auto const jd = copy_column_to_host<std::int16_t>(jcol);
      auto const md = copy_column_to_host<std::int16_t>(mcol);
      for (std::size_t r = 0; r < jd.size(); ++r) {
        if (jv[r]) { CHECK(jd[r] == md[r]); }
      }
    } else if (jcol.type().id() == cudf::type_id::STRING) {
      auto const jd = copy_string_column_to_host(jcol);
      auto const md = copy_string_column_to_host(mcol);
      for (std::size_t r = 0; r < jd.size(); ++r) {
        if (jv[r]) { CHECK(jd[r] == md[r]); }
      }
    }
  };

  auto check_tables_match = [&](cudf::table_view jtv, cudf::table_view mtv) {
    REQUIRE(jtv.num_columns() == mtv.num_columns());
    REQUIRE(jtv.num_rows() == mtv.num_rows());
    for (cudf::size_type c = 0; c < jtv.num_columns(); ++c) {
      CAPTURE(c);
      check_column_matches(jtv.column(c), mtv.column(c));
    }
  };

  SECTION(
    "single-tile input (1200 rows): 0%, ~1%, ~50%, and 100% selectivities with nullable "
    "predicate, mixed fixed-width + VARCHAR output_indices, and ascending survivors")
  {
    // One partial 4096-row tile: every warp of the 256-thread block handles a mix of live and
    // past-the-end rows across its 16 items. Multi-tile batches are covered in the
    // [filter_tiles] test case.
    constexpr cudf::size_type n_rows = 1200;
    std::vector<std::int32_t> col0_vals(n_rows);
    std::vector<bool> col0_valids(n_rows);
    std::vector<std::int64_t> col1_vals(n_rows);
    std::vector<bool> col1_valids(n_rows);
    std::vector<std::string> col2_strs(n_rows);
    std::vector<bool> col2_valids(n_rows);

    for (cudf::size_type i = 0; i < n_rows; ++i) {
      col0_vals[i]   = i % 100;        // 0..99 repeating
      col0_valids[i] = (i % 17) != 0;  // every 17th row is NULL in predicate column
      col1_vals[i]   = static_cast<std::int64_t>(i) * 1000LL - 50000LL;
      col1_valids[i] = (i % 13) != 0;
      col2_strs[i]   = "row_" + std::to_string(i) + "_payload";
      col2_valids[i] = (i % 19) != 0;
    }

    auto make_nullable_col = [&]<typename T>(cudf::type_id tid,
                                             std::vector<T> const& vals,
                                             std::vector<bool> const& valids) {
      auto mask  = cudf::create_null_mask(n_rows, cudf::mask_state::ALL_VALID, stream, mr);
      auto* mptr = static_cast<cudf::bitmask_type*>(mask.data());
      cudf::size_type nulls = 0;
      for (cudf::size_type i = 0; i < n_rows; ++i) {
        if (!valids[i]) {
          cudf::set_null_mask(mptr, i, i + 1, false, stream);
          ++nulls;
        }
      }
      auto col =
        cudf::make_numeric_column(cudf::data_type{tid}, n_rows, std::move(mask), nulls, stream, mr);
      REQUIRE(cudaMemcpy(col->mutable_view().data<T>(),
                         vals.data(),
                         n_rows * sizeof(T),
                         cudaMemcpyHostToDevice) == cudaSuccess);
      return col;
    };

    auto col0 = make_nullable_col(cudf::type_id::INT32, col0_vals, col0_valids);
    auto col1 = make_nullable_col(cudf::type_id::INT64, col1_vals, col1_valids);
    auto col2 = make_str_col(col2_strs, col2_valids);
    cudf::table_view tv{{col0->view(), col1->view(), col2->view()}};

    // Projections: reorder and select subset (VARCHAR col 2 and BIGINT col 1, omitting filter col
    // 0)
    std::array<cudf::size_type, 2> const proj_indices{2, 1};

    struct selectivity_case {
      char const* name;
      std::unique_ptr<ast_node> pred;
    };
    std::vector<selectivity_case> cases;
    // 0% selectivity: col0 < 0 (all values are 0..99 or NULL)
    cases.push_back(
      {"0% selectivity",
       make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(0))});
    // ~1% selectivity: col0 == 42 (~11 rows across the 5 blocks)
    cases.push_back(
      {"~1% selectivity",
       make_cmp(sirius::comparison_type::equal, make_ref_typed(0, int_t), make_int_const(42))});
    // ~50% selectivity: col0 >= 50 (NULL rows in col0 must be filtered out!)
    cases.push_back(
      {"~50% selectivity",
       make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_int_const(50))});
    // 100% selectivity (even with NULLs in col0): col0 IS NULL OR col0 >= 0
    {
      std::vector<std::unique_ptr<ast_node>> or_ch;
      or_ch.push_back(std::make_unique<ast_node>(
        sirius::ast::unary_op{sirius::ast::unary_op::kind::op_is_null, make_ref_typed(0, int_t)}));
      or_ch.push_back(
        make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_int_const(0)));
      cases.push_back({"100% selectivity",
                       std::make_unique<ast_node>(sirius::ast::conjunction{
                         sirius::ast::conjunction::kind::op_or, std::move(or_ch)})});
    }

    for (auto const& tc : cases) {
      CAPTURE(tc.name);
      exp_executor mat_exec(
        *tc.pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
      exp_executor jit_exec(
        *tc.pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

      // 1. select(input) -- all columns
      auto mat_all = mat_exec.select(tv);
      auto jit_all = jit_exec.select(tv);
      REQUIRE(mat_all != nullptr);
      REQUIRE(jit_all != nullptr);
      check_tables_match(jit_all->view(), mat_all->view());

      // 2. select(input, output_indices) -- projected columns
      auto mat_proj = mat_exec.select(tv, proj_indices);
      auto jit_proj = jit_exec.select(tv, proj_indices);
      REQUIRE(mat_proj != nullptr);
      REQUIRE(jit_proj != nullptr);
      check_tables_match(jit_proj->view(), mat_proj->view());

      // 3. select_with_survivors(input, output_indices, survivors)
      std::unique_ptr<cudf::column> mat_survivors;
      std::unique_ptr<cudf::column> jit_survivors;
      auto mat_surv_tbl = mat_exec.select_with_survivors(tv, proj_indices, mat_survivors);
      auto jit_surv_tbl = jit_exec.select_with_survivors(tv, proj_indices, jit_survivors);
      REQUIRE(mat_surv_tbl != nullptr);
      REQUIRE(jit_surv_tbl != nullptr);
      REQUIRE(mat_survivors != nullptr);
      REQUIRE(jit_survivors != nullptr);
      check_tables_match(jit_surv_tbl->view(), mat_surv_tbl->view());
      check_column_matches(jit_survivors->view(), mat_survivors->view());

      // Verify survivors are strictly ascending and non-nullable INT32
      CHECK(jit_survivors->type() == cudf::data_type{cudf::type_id::INT32});
      CHECK(jit_survivors->null_count() == 0);
      auto const h_surv = copy_column_to_host<std::int32_t>(jit_survivors->view());
      REQUIRE(static_cast<cudf::size_type>(h_surv.size()) == jit_surv_tbl->num_rows());
      for (std::size_t k = 1; k < h_surv.size(); ++k) {
        CHECK(h_surv[k - 1] < h_surv[k]);
      }
    }
  }

  SECTION("sliced input views (offset > 0) and 0-row empty input")
  {
    constexpr cudf::size_type total_rows = 600;
    std::vector<std::int32_t> vals(total_rows);
    std::vector<bool> valids(total_rows);
    std::vector<std::string> strs(total_rows);
    std::vector<bool> str_valids(total_rows, true);
    for (cudf::size_type i = 0; i < total_rows; ++i) {
      vals[i]   = i;
      valids[i] = (i % 5) != 0;
      strs[i]   = (i % 3 == 0) ? ("match_" + std::to_string(i)) : ("other_" + std::to_string(i));
    }

    auto batch = make_int32_batch_with_nulls(*space, vals, valids);
    auto ro    = batch->to_read_only();
    auto col0  = ro.get_data()->cast<gpu_table_representation>().get_table_view().column(0);
    auto col1  = make_str_col(strs, str_valids);

    // Slice from row 37 to 550 (513 rows -> 3 blocks, non-aligned offset 37)
    auto sliced0 = cudf::slice(col0, {37, 550}, stream)[0];
    auto sliced1 = cudf::slice(col1->view(), {37, 550}, stream)[0];
    cudf::table_view sliced_tv{{sliced0, sliced1}};

    // Predicate: col0 >= 100 AND col1 LIKE 'match_%'
    std::vector<std::unique_ptr<ast_node>> like_args;
    like_args.push_back(make_ref_typed(1, varchar_t));
    like_args.push_back(make_str_const("match_%"));
    auto like_node = make_func(
      sirius::function_id::like, std::move(like_args), logical_type::make(type_id::BOOLEAN));

    std::vector<std::unique_ptr<ast_node>> and_ch;
    and_ch.push_back(
      make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_int_const(100)));
    and_ch.push_back(std::move(like_node));
    auto pred = std::make_unique<ast_node>(
      sirius::ast::conjunction{sirius::ast::conjunction::kind::op_and, std::move(and_ch)});

    exp_executor mat_exec(
      *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
    exp_executor jit_exec(
      *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

    std::array<cudf::size_type, 2> const indices{1, 0};
    std::unique_ptr<cudf::column> mat_surv;
    std::unique_ptr<cudf::column> jit_surv;
    auto mat_out = mat_exec.select_with_survivors(sliced_tv, indices, mat_surv);
    auto jit_out = jit_exec.select_with_survivors(sliced_tv, indices, jit_surv);
    check_tables_match(jit_out->view(), mat_out->view());
    check_column_matches(jit_surv->view(), mat_surv->view());

    // Also test 0-row sliced input
    auto empty0 = cudf::slice(col0, {50, 50}, stream)[0];
    auto empty1 = cudf::slice(col1->view(), {50, 50}, stream)[0];
    cudf::table_view empty_tv{{empty0, empty1}};
    std::unique_ptr<cudf::column> empty_surv;
    auto empty_out = jit_exec.select_with_survivors(empty_tv, indices, empty_surv);
    REQUIRE(empty_out != nullptr);
    CHECK(empty_out->num_rows() == 0);
    REQUIRE(empty_out->num_columns() == 2);
    CHECK(empty_out->view().column(0).type().id() == cudf::type_id::STRING);
    CHECK(empty_out->view().column(1).type().id() == cudf::type_id::INT32);
    REQUIRE(empty_surv != nullptr);
    CHECK(empty_surv->size() == 0);
    CHECK(empty_surv->type().id() == cudf::type_id::INT32);
  }

  SECTION(
    "FilterSink with narrowed physical carriers (in-register Carrier Restoration & narrow-domain "
    "comparison) and in-tree Materialization Boundaries")
  {
    std::vector<std::int16_t> narrow_vals = {5, 15, 25, 35, 45, 55, 65, 75};
    auto col_narrow =
      make_carrier_column(*space, cudf::data_type{cudf::type_id::INT16}, narrow_vals);
    std::vector<std::string> str_vals = {"aa", "BBB", "cc", "DDD", "ee", "FFF", "gg", "HHH"};
    std::vector<bool> str_valids(8, true);
    auto col_str = make_str_col(str_vals, str_valids);
    cudf::table_view tv{{col_narrow->view(), col_str->view()}};

    // 1. Narrow-domain comparison in filter: narrow_col > 30
    auto narrow_cmp =
      make_cmp(sirius::comparison_type::gt, make_ref_typed(0, bigint_t), make_bigint_const(30));
    exp_executor jit_narrow(
      *narrow_cmp, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    exp_executor mat_narrow(
      *narrow_cmp, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});

    auto jit_n_out = jit_narrow.select(tv);
    auto mat_n_out = mat_narrow.select(tv);
    CHECK(jit_narrow.restored_reference_cast_count_for_testing() == 0);
    CHECK(jit_narrow.narrow_domain_comparison_count_for_testing() == 1);
    check_tables_match(jit_n_out->view(), mat_n_out->view());

    // 2. Filter with in-tree Materialization Boundary (upper(s) = 'DDD' OR narrow_col * 2 >= 110)
    std::vector<std::unique_ptr<ast_node>> up_args;
    up_args.push_back(make_ref_typed(1, varchar_t));
    auto up_node = make_func(sirius::function_id::upper, std::move(up_args), varchar_t);
    auto str_eq =
      make_cmp(sirius::comparison_type::equal, std::move(up_node), make_str_const("DDD"));

    std::vector<std::unique_ptr<ast_node>> mul_args;
    mul_args.push_back(make_ref_typed(0, bigint_t));
    mul_args.push_back(make_bigint_const(2));
    auto mul_node = make_func(sirius::function_id::mul, std::move(mul_args), bigint_t);
    auto num_ge =
      make_cmp(sirius::comparison_type::ge, std::move(mul_node), make_bigint_const(110));

    std::vector<std::unique_ptr<ast_node>> or_ch;
    or_ch.push_back(std::move(str_eq));
    or_ch.push_back(std::move(num_ge));
    auto boundary_pred = std::make_unique<ast_node>(
      sirius::ast::conjunction{sirius::ast::conjunction::kind::op_or, std::move(or_ch)});

    exp_executor jit_b(
      *boundary_pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    exp_executor mat_b(
      *boundary_pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});

    std::array<cudf::size_type, 1> const out_idx{1};
    std::unique_ptr<cudf::column> jit_surv;
    std::unique_ptr<cudf::column> mat_surv;
    auto jit_b_out = jit_b.select_with_survivors(tv, out_idx, jit_surv);
    auto mat_b_out = mat_b.select_with_survivors(tv, out_idx, mat_surv);
    CHECK(jit_b.restored_reference_cast_count_for_testing() == 0);
    check_tables_match(jit_b_out->view(), mat_b_out->view());
    check_column_matches(jit_surv->view(), mat_surv->view());
  }

  SECTION(
    "overflow in filter predicate throws invalid_input_exception unless guarded by TRY or "
    "short-circuited")
  {
    std::vector<std::int32_t> vals = {10, std::numeric_limits<std::int32_t>::max(), 20};
    std::vector<bool> valids       = {true, true, true};
    auto batch                     = make_int32_batch_with_nulls(*space, vals, valids);
    auto ro                        = batch->to_read_only();
    auto tv = ro.get_data()->cast<gpu_table_representation>().get_table_view();

    auto make_ovf_add = [&]() {
      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(make_ref_typed(0, int_t));
      add_args.push_back(make_int_const(1));
      return make_func(sirius::function_id::add, std::move(add_args), int_t);
    };

    // 1. Unguarded overflow in filter predicate (col0 + 1 > 0) -> throws invalid_input_exception
    {
      auto pred = make_cmp(sirius::comparison_type::gt, make_ovf_add(), make_int_const(0));
      exp_executor jit_exec(
        *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      REQUIRE_THROWS_AS(jit_exec.select(tv), sirius::invalid_input_exception);

      std::array<cudf::size_type, 1> const idx{0};
      std::unique_ptr<cudf::column> surv;
      REQUIRE_THROWS_AS(jit_exec.select_with_survivors(tv, idx, surv),
                        sirius::invalid_input_exception);
    }

    // 2. Guarded by TRY: TRY(col0 + 1) > 15 -> row 1 overflows to NULL (filtered out), row 2 (21 >
    // 15) survives!
    {
      auto try_add = std::make_unique<ast_node>(
        sirius::ast::unary_op{sirius::ast::unary_op::kind::op_try, make_ovf_add()});
      auto pred = make_cmp(sirius::comparison_type::gt, std::move(try_add), make_int_const(15));
      exp_executor jit_exec(
        *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      std::array<cudf::size_type, 1> const idx{0};
      std::unique_ptr<cudf::column> surv;
      auto out = jit_exec.select_with_survivors(tv, idx, surv);
      REQUIRE(out != nullptr);
      CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
            std::vector<std::int32_t>{20});
      CHECK(copy_column_to_host<std::int32_t>(surv->view()) == std::vector<std::int32_t>{2});
    }

    // 3. Short-circuited by Kleene AND: (col0 < 100) AND (col0 + 1 > 0) -> row 1 has col0 < 100
    // FALSE, so col0 + 1 is not evaluated!
    {
      std::vector<std::unique_ptr<ast_node>> and_ch;
      and_ch.push_back(
        make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(100)));
      and_ch.push_back(make_cmp(sirius::comparison_type::gt, make_ovf_add(), make_int_const(0)));
      auto pred = std::make_unique<ast_node>(
        sirius::ast::conjunction{sirius::ast::conjunction::kind::op_and, std::move(and_ch)});
      exp_executor jit_exec(
        *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      auto out = jit_exec.select(tv);
      REQUIRE(out != nullptr);
      CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
            std::vector<std::int32_t>{10, 20});
    }
  }
}

namespace {

/**
 * @brief Device memory resource that hands out every block filled with 0xFF bytes, so that code
 *        which relies on new memory being zero fails whatever the upstream resource returns.
 */
class dirty_memory_resource {
 public:
  explicit dirty_memory_resource(rmm::device_async_resource_ref upstream) : _upstream(upstream) {}

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment)
  {
    auto* const block = _upstream.allocate(stream, bytes, alignment);
    // A blocking fill, so that it precedes the caller's first use of the block on any stream.
    if (bytes > 0 && cudaMemset(block, 0xFF, bytes) != cudaSuccess) {
      _upstream.deallocate(stream, block, bytes, alignment);
      throw std::runtime_error("dirty_memory_resource: cudaMemset failed");
    }
    return block;
  }

  void deallocate(::cuda::stream_ref stream,
                  void* block,
                  std::size_t bytes,
                  std::size_t alignment) noexcept
  {
    _upstream.deallocate(stream, block, bytes, alignment);
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment)
  {
    return allocate(::cuda::stream_ref{cudaStream_t{nullptr}}, bytes, alignment);
  }

  void deallocate_sync(void* block, std::size_t bytes, std::size_t alignment) noexcept
  {
    deallocate(::cuda::stream_ref{cudaStream_t{nullptr}}, block, bytes, alignment);
  }

  bool operator==(dirty_memory_resource const& other) const noexcept
  {
    return _upstream == other._upstream;
  }

  friend void get_property(dirty_memory_resource const&, ::cuda::mr::device_accessible) noexcept {}

 private:
  rmm::device_async_resource_ref _upstream;
};

}  // namespace

TEST_CASE(
  "nvrtc_jit - Materialization Boundaries are evaluated only for trees a fused kernel accepts",
  "[expression_evaluator][nvrtc_jit][compile_planning]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const varchar_t = logical_type::make(type_id::VARCHAR);
  auto const bigint_t  = logical_type::make(type_id::BIGINT);
  auto const struct_t  = logical_type::make(type_id::STRUCT);

  std::vector<std::string> const strs{"x", "X", "abc", "", "xx", "x", "Abc", "X"};
  std::vector<bool> const str_valids{true, true, true, true, true, false, true, true};
  auto const col_s = make_bulk_strings(strs, str_valids, stream, mr);
  auto const col_a = make_bulk_column<std::int64_t>(
    cudf::data_type{cudf::type_id::INT64}, {1, 2, 3, 4, 5, 6, 7, 8}, {}, stream, mr);
  auto const col_b = make_bulk_column<std::int64_t>(
    cudf::data_type{cudf::type_id::INT64}, {10, 0, 10, 0, 10, 0, 10, 0}, {}, stream, mr);
  auto const col_c = make_bulk_column<std::int64_t>(
    cudf::data_type{cudf::type_id::INT64}, {5, 5, 5, 5, 5, 5, 5, 5}, {}, stream, mr);
  cudf::table_view const tv{{col_s->view(), col_a->view(), col_b->view(), col_c->view()}};

  auto upper_s = [&] {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, varchar_t));
    return make_func(sirius::function_id::upper, std::move(args), varchar_t);
  };
  auto upper_s_eq_x = [&] {
    return make_cmp(sirius::comparison_type::equal, upper_s(), make_str_const("X"));
  };
  auto binary = [&](sirius::function_id fid,
                    std::unique_ptr<ast_node> l,
                    std::unique_ptr<ast_node> r,
                    logical_type ret) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(std::move(l));
    args.push_back(std::move(r));
    return make_func(fid, std::move(args), ret);
  };
  auto make_policy = [](exp_strategy_enum s) { return sirius::expression_query_policy{s}; };

  SECTION("a tree no fused kernel can compute evaluates none of its boundaries for NVRTC_JIT")
  {
    // row(upper(s)) is STRUCT, so neither it nor its boundary-only child compiles.
    std::vector<std::unique_ptr<ast_node>> row_args;
    row_args.push_back(upper_s());
    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    exprs.push_back(make_func(sirius::function_id::row, std::move(row_args), struct_t));

    exp_executor jit_exec(exprs, mr, stream, make_policy(exp_strategy_enum::NVRTC_JIT));
    auto const out = jit_exec.evaluate(tv);
    REQUIRE(out->num_columns() == 1);
    CHECK(out->num_rows() == tv.num_rows());
    CHECK(out->get_column(0).type().id() == cudf::type_id::STRUCT);
    CHECK(jit_exec.materialization_boundary_count_for_testing() == 0);
  }

  SECTION("a boundary under an uncompilable ancestor is evaluated once")
  {
    // The VARCHAR CASE cannot be a fused kernel's output, but its WHEN can.
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back({upper_s_eq_x(), make_ref_typed(0, varchar_t)});
    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    exprs.push_back(std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), make_str_const("none"), varchar_t}));

    exp_executor jit_exec(exprs, mr, stream, make_policy(exp_strategy_enum::NVRTC_JIT));
    exp_executor mat_exec(exprs, mr, stream, make_policy(exp_strategy_enum::MATERIALIZE));
    auto const jit_out = jit_exec.evaluate(tv);
    auto const mat_out = mat_exec.evaluate(tv);
    CHECK(jit_exec.materialization_boundary_count_for_testing() == 1);
    expect_tables_equal(jit_out->view(), mat_out->view());
  }

  SECTION("a mixed VARCHAR and fixed-width projection evaluates each boundary once")
  {
    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    exprs.push_back(upper_s());
    std::vector<std::unique_ptr<ast_node>> len_args;
    len_args.push_back(upper_s());
    exprs.push_back(binary(sirius::function_id::add,
                           make_func(sirius::function_id::strlen, std::move(len_args), bigint_t),
                           make_ref_typed(1, bigint_t),
                           bigint_t));

    exp_executor jit_exec(exprs, mr, stream, make_policy(exp_strategy_enum::NVRTC_JIT));
    exp_executor mat_exec(exprs, mr, stream, make_policy(exp_strategy_enum::MATERIALIZE));
    auto const jit_out = jit_exec.evaluate(tv);
    auto const mat_out = mat_exec.evaluate(tv);
    CHECK(jit_exec.materialization_boundary_count_for_testing() == 1);
    expect_tables_equal(jit_out->view(), mat_out->view());
  }

  SECTION("a filter whose predicate has a boundary is accepted")
  {
    // upper(s) = 'X' AND a + b > c
    std::vector<std::unique_ptr<ast_node>> and_args;
    and_args.push_back(upper_s_eq_x());
    and_args.push_back(make_cmp(sirius::comparison_type::gt,
                                binary(sirius::function_id::add,
                                       make_ref_typed(1, bigint_t),
                                       make_ref_typed(2, bigint_t),
                                       bigint_t),
                                make_ref_typed(3, bigint_t)));
    auto const pred = make_conj(sirius::ast::conjunction::kind::op_and, std::move(and_args));
    REQUIRE(pred->return_type().id() == type_id::BOOLEAN);

    exp_executor jit_exec(*pred, mr, stream, make_policy(exp_strategy_enum::NVRTC_JIT));
    exp_executor mat_exec(*pred, mr, stream, make_policy(exp_strategy_enum::MATERIALIZE));
    std::array<cudf::size_type, 2> const out_idx{0, 1};
    auto const jit_out = jit_exec.select(tv, out_idx);
    auto const mat_out = mat_exec.select(tv, out_idx);
    CHECK(jit_exec.materialization_boundary_count_for_testing() == 1);
    CHECK(jit_out->num_rows() == 2);
    expect_tables_equal(jit_out->view(), mat_out->view());
  }
}

TEST_CASE("nvrtc_jit - multi-tile FilterSink compaction (scatter kernel) matches MATERIALIZE",
          "[expression_evaluator][nvrtc_jit][filter_tiles]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t     = logical_type::make(type_id::INTEGER);
  auto const bigint_t  = logical_type::make(type_id::BIGINT);
  auto const varchar_t = logical_type::make(type_id::VARCHAR);
  auto const bool_t    = logical_type::make(type_id::BOOLEAN);

  // 20,000 rows: 4 full 4096-row tiles and a 3,616-row partial tile. 100,003 rows: 24 full tiles
  // and a 1,699-row partial tile whose row count is not a multiple of 32, so the last ballot
  // word is partial too.
  for (cudf::size_type const n_rows : {20'000, 100'003}) {
    CAPTURE(n_rows);
    std::vector<std::int32_t> col0_vals(n_rows);
    std::vector<bool> col0_valids(n_rows);
    std::vector<std::int64_t> col1_vals(n_rows);
    std::vector<std::string> col2_strs(n_rows);
    std::vector<bool> col2_valids(n_rows);
    for (cudf::size_type i = 0; i < n_rows; ++i) {
      col0_vals[i]   = i % 1000;
      col0_valids[i] = (i % 97) != 0;
      col1_vals[i]   = static_cast<std::int64_t>(i) * 7 - 1000;
      col2_strs[i]   = "row_" + std::to_string(i) + "_v";
      col2_valids[i] = (i % 53) != 0;
    }
    auto col0 = make_bulk_column<std::int32_t>(
      cudf::data_type{cudf::type_id::INT32}, col0_vals, col0_valids, stream, mr);
    auto col1 = make_bulk_column<std::int64_t>(
      cudf::data_type{cudf::type_id::INT64}, col1_vals, {}, stream, mr);
    auto col2 = make_bulk_strings(col2_strs, col2_valids, stream, mr);
    cudf::table_view tv{{col0->view(), col1->view(), col2->view()}};
    std::array<cudf::size_type, 2> const proj_indices{2, 1};

    struct selectivity_case {
      char const* name;
      std::unique_ptr<ast_node> pred;
    };
    std::vector<selectivity_case> cases;
    cases.push_back(
      {"0%", make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(0))});
    cases.push_back(
      {"sparse ~0.1%",
       make_cmp(sirius::comparison_type::equal, make_ref_typed(0, int_t), make_int_const(7))});
    cases.push_back(
      {"~50%",
       make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_int_const(500))});
    cases.push_back(
      {"dense ~99.9%",
       make_cmp(sirius::comparison_type::not_equal, make_ref_typed(0, int_t), make_int_const(3))});
    {
      std::vector<std::unique_ptr<ast_node>> or_ch;
      or_ch.push_back(
        make_unary(sirius::ast::unary_op::kind::op_is_null, make_ref_typed(0, int_t)));
      or_ch.push_back(
        make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_int_const(0)));
      cases.push_back({"100%", make_conj(sirius::ast::conjunction::kind::op_or, std::move(or_ch))});
    }
    {
      // A string predicate (generic LIKE) and a 64-bit comparison in one multi-tile filter.
      std::vector<std::unique_ptr<ast_node>> like_args;
      like_args.push_back(make_ref_typed(2, varchar_t));
      like_args.push_back(make_str_const("row_1%"));
      std::vector<std::unique_ptr<ast_node>> and_ch;
      and_ch.push_back(make_func(sirius::function_id::like, std::move(like_args), bool_t));
      and_ch.push_back(
        make_cmp(sirius::comparison_type::gt, make_ref_typed(1, bigint_t), make_bigint_const(0)));
      cases.push_back({"string LIKE and INT64 compare",
                       make_conj(sirius::ast::conjunction::kind::op_and, std::move(and_ch))});
    }

    for (auto const& tc : cases) {
      CAPTURE(tc.name);
      exp_executor mat_exec(
        *tc.pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
      exp_executor jit_exec(
        *tc.pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

      expect_tables_equal(jit_exec.select(tv)->view(), mat_exec.select(tv)->view());
      expect_tables_equal(jit_exec.select(tv, proj_indices)->view(),
                          mat_exec.select(tv, proj_indices)->view());

      std::unique_ptr<cudf::column> mat_survivors;
      std::unique_ptr<cudf::column> jit_survivors;
      auto mat_tbl = mat_exec.select_with_survivors(tv, proj_indices, mat_survivors);
      auto jit_tbl = jit_exec.select_with_survivors(tv, proj_indices, jit_survivors);
      expect_tables_equal(jit_tbl->view(), mat_tbl->view());
      REQUIRE(jit_survivors != nullptr);
      REQUIRE(mat_survivors != nullptr);
      expect_columns_equal(jit_survivors->view(), mat_survivors->view());
      CHECK(jit_survivors->null_count() == 0);
      auto const h_surv = copy_column_to_host<std::int32_t>(jit_survivors->view());
      REQUIRE(static_cast<cudf::size_type>(h_surv.size()) == jit_tbl->num_rows());
      std::size_t descents = 0;
      for (std::size_t k = 1; k < h_surv.size(); ++k) {
        if (h_surv[k - 1] >= h_surv[k]) { ++descents; }
      }
      CHECK(descents == 0);
      if (!h_surv.empty()) {
        CHECK(h_surv.front() >= 0);
        CHECK(h_surv.back() < n_rows);
      }
    }
  }
}

TEST_CASE("nvrtc_jit - FilterSink matches MATERIALIZE at every tile and warp boundary",
          "[expression_evaluator][nvrtc_jit][filter_tiles]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t     = logical_type::make(type_id::INTEGER);
  auto const varchar_t = logical_type::make(type_id::VARCHAR);
  auto const bool_t    = logical_type::make(type_id::BOOLEAN);

  // A ballot word covers 32 rows, a warp's 16 ballot words cover 512 rows, and a tile is 4096 rows:
  // the row counts sit on and around each of those edges, down to a single row. Up to 4095 rows
  // only the last-tile loop runs, at 4096 and 8192 only the full-tile loop, otherwise both. From
  // 4097 rows on, the survivors are written by the scatter kernel, whose last tile ends on a warp
  // edge at 4608 rows.
  auto const n_rows = GENERATE(as<cudf::size_type>{},
                               1,
                               31,
                               32,
                               33,
                               255,
                               256,
                               257,
                               511,
                               512,
                               513,
                               4095,
                               4096,
                               4097,
                               4607,
                               4608,
                               4609,
                               8192,
                               9000);
  // `no_mask` columns carry no null mask, so the predicate is statically non-null; `none` columns
  // carry a mask with every row valid.
  enum class null_pattern { no_mask, none, every_eleventh, last_row, all };
  auto const pattern = GENERATE(null_pattern::no_mask,
                                null_pattern::none,
                                null_pattern::every_eleventh,
                                null_pattern::last_row,
                                null_pattern::all);
  CAPTURE(n_rows, static_cast<int>(pattern));

  std::vector<std::int32_t> col0_vals(n_rows);
  std::vector<std::string> col1_strs(n_rows);
  std::vector<bool> valids(pattern == null_pattern::no_mask ? 0 : n_rows);
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    col0_vals[i] = i % 1000;
    col1_strs[i] = "row_" + std::to_string(i % 40) + "_v" + std::to_string(i % 7);
    switch (pattern) {
      case null_pattern::no_mask: break;
      case null_pattern::none: valids[i] = true; break;
      case null_pattern::every_eleventh: valids[i] = (i % 11) != 0; break;
      case null_pattern::last_row: valids[i] = i != n_rows - 1; break;
      case null_pattern::all: valids[i] = false; break;
    }
  }
  auto col0 = make_bulk_column<std::int32_t>(
    cudf::data_type{cudf::type_id::INT32}, col0_vals, valids, stream, mr);
  auto col1 = make_bulk_strings(col1_strs, valids, stream, mr);
  cudf::table_view tv{{col0->view(), col1->view()}};

  auto const string_call = [&](sirius::function_id fid, std::string const& constant) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(1, varchar_t));
    args.push_back(make_str_const(constant));
    return make_func(fid, std::move(args), bool_t);
  };

  struct predicate_case {
    char const* name;
    std::unique_ptr<ast_node> pred;
  };
  std::vector<predicate_case> cases;
  cases.push_back(
    {"integer comparison",
     make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_int_const(500))});
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, int_t));
    args.push_back(make_int_const(1));
    cases.push_back({"comparison of a sum that can overflow",
                     make_cmp(sirius::comparison_type::gt,
                              make_func(sirius::function_id::add, std::move(args), int_t),
                              make_int_const(250))});
  }
  cases.push_back(
    {"string equality",
     make_cmp(
       sirius::comparison_type::equal, make_ref_typed(1, varchar_t), make_str_const("row_17_v3"))});
  cases.push_back({"multi-literal LIKE", string_call(sirius::function_id::like, "%w_1%v%")});
  cases.push_back({"backtracking LIKE", string_call(sirius::function_id::like, "row_3%_v_")});
  {
    std::vector<std::unique_ptr<ast_node>> or_ch;
    or_ch.push_back(make_unary(sirius::ast::unary_op::kind::op_is_null, make_ref_typed(0, int_t)));
    or_ch.push_back(
      make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_int_const(0)));
    cases.push_back(
      {"every row survives", make_conj(sirius::ast::conjunction::kind::op_or, std::move(or_ch))});
  }

  std::array<cudf::size_type, 2> const out_indices{1, 0};
  for (auto const& tc : cases) {
    CAPTURE(tc.name);
    exp_executor mat_exec(*tc.pred,
                          mr,
                          stream,
                          sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE},
                          exp_executor::default_min_ast_size,
                          /*like_swar_fastpath=*/false);
    exp_executor jit_exec(*tc.pred,
                          mr,
                          stream,
                          sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT},
                          exp_executor::default_min_ast_size,
                          /*like_swar_fastpath=*/true);
    std::unique_ptr<cudf::column> mat_survivors;
    std::unique_ptr<cudf::column> jit_survivors;
    auto mat_tbl = mat_exec.select_with_survivors(tv, out_indices, mat_survivors);
    auto jit_tbl = jit_exec.select_with_survivors(tv, out_indices, jit_survivors);
    expect_tables_equal(jit_tbl->view(), mat_tbl->view());
    REQUIRE(jit_survivors != nullptr);
    REQUIRE(mat_survivors != nullptr);
    expect_columns_equal(jit_survivors->view(), mat_survivors->view());
  }
}

TEST_CASE("nvrtc_jit - FilterSink keeps the survivors of a batch of many tiles in row order",
          "[expression_evaluator][nvrtc_jit][filter_tiles]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  // The predicate kernel adds to the status words and to the group totals of its workspace, which
  // therefore must not rely on the memory it is given being zero.
  dirty_memory_resource dirty{get_resource_ref(*space)};
  rmm::device_async_resource_ref mr{dirty};

  auto const int_t     = logical_type::make(type_id::INTEGER);
  auto const varchar_t = logical_type::make(type_id::VARCHAR);
  // A scatter block finds where its tile's survivors start from the totals of the groups of 256
  // tiles before its group and the counts of the tiles before it in its group. 256 tiles make one
  // group and one more row starts a second. The batch that does not end on a tile edge ends in a
  // partial tile and a partial ballot word.
  constexpr cudf::size_type tile_rows = 4096;
  auto const n_rows                   = GENERATE_COPY(as<cudf::size_type>{},
                                    255 * tile_rows,
                                    256 * tile_rows,
                                    256 * tile_rows + 1,
                                    513 * tile_rows + 1699);
  CAPTURE(n_rows);

  // The value is 0 in every row of each fifth tile and spread over [0, 1024) elsewhere, so the
  // tile counts differ widely. Every seventh row of the nullable column is NULL.
  std::vector<std::int32_t> vals(static_cast<std::size_t>(n_rows));
  std::vector<bool> valids(static_cast<std::size_t>(n_rows));
  std::vector<std::string> strs(static_cast<std::size_t>(n_rows));
  std::vector<std::int32_t> expected_small;
  std::vector<std::int32_t> expected_small_valid;
  std::vector<std::int32_t> expected_zero;
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    auto const scrambled = (static_cast<std::uint32_t>(i) * 2654435761U) >> 22U;
    vals[i]              = (i / tile_rows) % 5 == 0 ? 0 : static_cast<std::int32_t>(scrambled);
    valids[i]            = i % 7 != 0;
    strs[i]              = "v" + std::to_string(vals[i]);
    if (vals[i] < 32) { expected_small.push_back(i); }
    if (vals[i] < 32 && valids[i]) { expected_small_valid.push_back(i); }
    if (vals[i] == 0) { expected_zero.push_back(i); }
  }
  auto const int32_type = cudf::data_type{cudf::type_id::INT32};
  auto col0             = make_bulk_column<std::int32_t>(int32_type, vals, {}, stream, mr);
  auto col1             = make_bulk_column<std::int32_t>(int32_type, vals, valids, stream, mr);
  auto col2             = make_bulk_strings(strs, {}, stream, mr);
  cudf::table_view const tv{{col0->view(), col1->view(), col2->view()}};

  struct predicate_case {
    char const* name;
    std::unique_ptr<ast_node> pred;
    std::vector<std::int32_t> const* expected;
  };
  std::vector<predicate_case> cases;
  cases.push_back(
    {"integer comparison",
     make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(32)),
     &expected_small});
  cases.push_back(
    {"nullable integer comparison",
     make_cmp(sirius::comparison_type::lt, make_ref_typed(1, int_t), make_int_const(32)),
     &expected_small_valid});
  cases.push_back(
    {"string equality",
     make_cmp(sirius::comparison_type::equal, make_ref_typed(2, varchar_t), make_str_const("v0")),
     &expected_zero});

  std::array<cudf::size_type, 1> const out_indices{0};
  for (auto const& tc : cases) {
    CAPTURE(tc.name);
    exp_executor jit_exec(
      *tc.pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    std::unique_ptr<cudf::column> survivors;
    auto const filtered = jit_exec.select_with_survivors(tv, out_indices, survivors);
    REQUIRE(survivors != nullptr);
    REQUIRE(filtered->num_rows() == static_cast<cudf::size_type>(tc.expected->size()));
    CHECK(copy_column_to_host<std::int32_t>(survivors->view()) == *tc.expected);
  }
}

// Hidden: the batch needs about 1.5 GB of device memory, which the test memory space does not
// have, so the test allocates outside it. Run it with `sirius_unittest "[.filter_tile_groups]"`.
TEST_CASE(
  "nvrtc_jit - FilterSink keeps the survivors of a batch of more than 65536 tiles in row "
  "order",
  "[expression_evaluator][nvrtc_jit][filter_tiles][.filter_tile_groups]")
{
  auto stream = cudf::get_default_stream();
  rmm::mr::cuda_memory_resource device_memory;
  dirty_memory_resource dirty{device_memory};
  rmm::device_async_resource_ref mr{dirty};

  // Each thread of a scatter block reads every 256th total of the groups of 256 tiles before the
  // block's group, so only from the 258th group on does a thread read a second total.
  constexpr cudf::size_type tile_rows = 4096;
  constexpr cudf::size_type n_rows    = (257 * 256 + 1) * tile_rows + 1699;

  // Every row of each 997th tile survives and about 0.2 % of the rows elsewhere.
  std::vector<std::int8_t> vals(static_cast<std::size_t>(n_rows));
  std::vector<std::int32_t> expected;
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    auto const scrambled = (static_cast<std::uint32_t>(i) * 2654435761U) >> 22U;
    vals[i]              = ((i / tile_rows) % 997 == 0 || scrambled < 2) ? 1 : 0;
    if (vals[i] != 0) { expected.push_back(i); }
  }
  auto col =
    make_bulk_column<std::int8_t>(cudf::data_type{cudf::type_id::BOOL8}, vals, {}, stream, mr);
  auto const pred = make_ref_typed(0, logical_type::make(type_id::BOOLEAN));
  exp_executor jit_exec(
    *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

  std::array<cudf::size_type, 1> const out_indices{0};
  std::unique_ptr<cudf::column> survivors;
  auto const filtered =
    jit_exec.select_with_survivors(cudf::table_view{{col->view()}}, out_indices, survivors);
  REQUIRE(survivors != nullptr);
  REQUIRE(filtered->num_rows() == static_cast<cudf::size_type>(expected.size()));
  CHECK(copy_column_to_host<std::int32_t>(survivors->view()) == expected);
}

TEST_CASE("nvrtc_jit - FilterSink raises an overflow exactly when a row of the batch overflows",
          "[expression_evaluator][nvrtc_jit][filter_tiles]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t = logical_type::make(type_id::INTEGER);
  // Up to 4095 rows only the partial-tile loop runs, at 4096 and 8192 only the full-tile loop,
  // otherwise both: 4097 and 9000 rows end in a partial tile that follows full ones.
  auto const n_rows = GENERATE(as<cudf::size_type>{}, 1, 33, 4095, 4096, 4097, 8192, 9000);
  CAPTURE(n_rows);

  std::vector<std::unique_ptr<ast_node>> args;
  args.push_back(make_ref_typed(0, int_t));
  args.push_back(make_int_const(1));
  auto const pred = make_cmp(sirius::comparison_type::gt,
                             make_func(sirius::function_id::add, std::move(args), int_t),
                             make_int_const(0));
  exp_executor jit_exec(
    *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

  auto const int_max = std::numeric_limits<std::int32_t>::max();
  auto const select  = [&](std::vector<std::int32_t> const& vals, std::vector<bool> const& valids) {
    auto col = make_bulk_column<std::int32_t>(
      cudf::data_type{cudf::type_id::INT32}, vals, valids, stream, mr);
    return jit_exec.select(cudf::table_view{{col->view()}});
  };

  SECTION("the first row overflows")
  {
    std::vector<std::int32_t> vals(n_rows, 0);
    vals.front() = int_max;
    REQUIRE_THROWS_AS(select(vals, {}), sirius::invalid_input_exception);
  }
  SECTION("a row in the middle overflows")
  {
    std::vector<std::int32_t> vals(n_rows, 0);
    vals[n_rows / 2] = int_max;
    REQUIRE_THROWS_AS(select(vals, {}), sirius::invalid_input_exception);
  }
  SECTION("the last row overflows")
  {
    std::vector<std::int32_t> vals(n_rows, 0);
    vals.back() = int_max;
    REQUIRE_THROWS_AS(select(vals, {}), sirius::invalid_input_exception);
  }
  SECTION("NULL rows whose payload would overflow raise nothing")
  {
    std::vector<std::int32_t> vals(n_rows, 0);
    std::vector<bool> valids(n_rows, true);
    for (auto const null_row : {cudf::size_type{0}, n_rows / 2, n_rows - 1}) {
      vals[null_row]   = int_max;
      valids[null_row] = false;
    }
    CHECK(select(vals, valids)->num_rows() == std::ranges::count(valids, true));
  }
  SECTION("overflowing rows of the column outside a sliced batch raise nothing")
  {
    // The batch is a slice with a full tile of overflowing rows after it, which a partial tile's
    // items past the end of the batch would read if the row guard were missing.
    constexpr cudf::size_type rows_before = 7;
    constexpr cudf::size_type rows_after  = 4096;
    std::vector<std::int32_t> vals(rows_before + n_rows + rows_after, int_max);
    std::fill_n(vals.begin() + rows_before, n_rows, 0);
    auto col =
      make_bulk_column<std::int32_t>(cudf::data_type{cudf::type_id::INT32}, vals, {}, stream, mr);
    auto const batch = cudf::slice(col->view(), {rows_before, rows_before + n_rows}, stream)[0];
    CHECK(jit_exec.select(cudf::table_view{{batch}})->num_rows() == n_rows);
  }
}

TEST_CASE("nvrtc_jit - ProjectSink matches MATERIALIZE at every tile and warp boundary",
          "[expression_evaluator][nvrtc_jit][project_tiles]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t    = logical_type::make(type_id::INTEGER);
  auto const bigint_t = logical_type::make(type_id::BIGINT);
  auto const dbl_t    = logical_type::make(type_id::DOUBLE);
  auto const dec38_2  = logical_type::make_decimal(38, 2);

  // A validity word covers 32 rows, a thread's items are 256 rows apart, and a tile is 1024 rows:
  // the row counts sit on and around each of those edges, down to a single row.
  auto const n_rows = GENERATE(
    as<cudf::size_type>{}, 1, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025, 2048, 2500, 4133);
  enum class null_pattern { none, every_eleventh, last_row, all };
  auto const pattern = GENERATE(
    null_pattern::none, null_pattern::every_eleventh, null_pattern::last_row, null_pattern::all);
  CAPTURE(n_rows, static_cast<int>(pattern));

  std::vector<std::int32_t> col0_vals(n_rows);
  std::vector<bool> col0_valids(n_rows);
  std::vector<std::int64_t> col1_vals(n_rows);
  std::vector<double> col2_vals(n_rows);
  std::vector<__int128_t> col3_vals(n_rows);
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    col0_vals[i] = i % 1000;
    switch (pattern) {
      case null_pattern::none: col0_valids[i] = true; break;
      case null_pattern::every_eleventh: col0_valids[i] = (i % 11) != 0; break;
      case null_pattern::last_row: col0_valids[i] = i != n_rows - 1; break;
      case null_pattern::all: col0_valids[i] = false; break;
    }
    col1_vals[i] = static_cast<std::int64_t>(i) - 2000;
    col2_vals[i] = static_cast<double>(i) * 0.25;
    col3_vals[i] = static_cast<__int128_t>(i) * 1'000'000'000'000LL - 50'000;
  }
  auto const col0_nulls = static_cast<cudf::size_type>(std::ranges::count(col0_valids, false));
  auto col0             = make_bulk_column<std::int32_t>(
    cudf::data_type{cudf::type_id::INT32}, col0_vals, col0_valids, stream, mr);
  auto col1 = make_bulk_column<std::int64_t>(
    cudf::data_type{cudf::type_id::INT64}, col1_vals, {}, stream, mr);
  auto col2 =
    make_bulk_column<double>(cudf::data_type{cudf::type_id::FLOAT64}, col2_vals, {}, stream, mr);
  auto col3 = make_bulk_column<__int128_t>(
    cudf::data_type{cudf::type_id::DECIMAL128, -2}, col3_vals, {}, stream, mr);
  cudf::table_view tv{{col0->view(), col1->view(), col2->view(), col3->view()}};

  // CASE WHEN col1 <cmp> -5000 THEN col1 ELSE NULL END: a nullable output whose rows are all
  // valid (gt) or all NULL (lt), since every col1 value is above -5000.
  auto const bigint_or_null = [&](sirius::comparison_type cmp) {
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back(sirius::ast::case_expr::when_then{
      make_cmp(cmp, make_ref_typed(1, bigint_t), make_bigint_const(-5000)),
      make_ref_typed(1, bigint_t)});
    return std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), make_null_const(bigint_t), bigint_t});
  };

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, int_t));
    args.push_back(make_int_const(1));
    exprs.push_back(make_func(sirius::function_id::add, std::move(args), int_t));  // nullable
  }
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(1, bigint_t));
    args.push_back(make_bigint_const(2));
    exprs.push_back(make_func(sirius::function_id::mul, std::move(args), bigint_t));  // non-null
  }
  {
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back(sirius::ast::case_expr::when_then{
      make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(500)),
      make_ref_typed(0, int_t)});
    exprs.push_back(std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), make_null_const(int_t), int_t}));  // nullable
  }
  exprs.push_back(
    make_unary(sirius::ast::unary_op::kind::op_is_null, make_ref_typed(0, int_t)));  // non-null
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(2, dbl_t));
    args.push_back(make_double_const(0.5));
    exprs.push_back(make_func(sirius::function_id::mul, std::move(args), dbl_t));  // non-null
  }
  exprs.push_back(bigint_or_null(sirius::comparison_type::gt));
  exprs.push_back(bigint_or_null(sirius::comparison_type::lt));
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(3, dec38_2));
    args.push_back(make_dec128_const(125, 38, 2));
    exprs.push_back(make_func(sirius::function_id::add, std::move(args), dec38_2));  // non-null
  }
  {
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back(sirius::ast::case_expr::when_then{
      make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(500)),
      make_ref_typed(3, dec38_2)});
    exprs.push_back(std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), make_null_const(dec38_2), dec38_2}));  // nullable
  }
  exprs.push_back(make_cmp(
    sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(500)));  // nullable

  exp_executor mat_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto mat_out = mat_exec.evaluate(tv);
  auto jit_out = jit_exec.evaluate(tv);
  expect_tables_equal(jit_out->view(), mat_out->view());
  CHECK(jit_out->view().column(0).null_count() == col0_nulls);
  CHECK(jit_out->view().column(1).null_count() == 0);
  CHECK(jit_out->view().column(3).null_count() == 0);
  CHECK(jit_out->view().column(5).null_count() == 0);
  CHECK(jit_out->view().column(6).null_count() == n_rows);
  CHECK(jit_out->view().column(7).null_count() == 0);
  CHECK(jit_out->view().column(9).null_count() == col0_nulls);
}

TEST_CASE("nvrtc_jit - ProjectSink raises an overflow exactly when a row of the batch overflows",
          "[expression_evaluator][nvrtc_jit][project_tiles]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t = logical_type::make(type_id::INTEGER);
  // 1025 and 2500 rows end in a tile whose items past the batch evaluate the last row again.
  auto const n_rows = GENERATE(as<cudf::size_type>{}, 1, 33, 1024, 1025, 2500);
  CAPTURE(n_rows);

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, int_t));
    args.push_back(make_int_const(1));
    exprs.push_back(make_func(sirius::function_id::add, std::move(args), int_t));
  }
  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

  auto const int_max  = std::numeric_limits<std::int32_t>::max();
  auto const evaluate = [&](std::vector<std::int32_t> const& vals,
                            std::vector<bool> const& valids) {
    auto col = make_bulk_column<std::int32_t>(
      cudf::data_type{cudf::type_id::INT32}, vals, valids, stream, mr);
    return jit_exec.evaluate(cudf::table_view{{col->view()}});
  };

  SECTION("the first row overflows")
  {
    std::vector<std::int32_t> vals(n_rows, 0);
    vals.front() = int_max;
    REQUIRE_THROWS_AS(evaluate(vals, {}), sirius::invalid_input_exception);
  }
  SECTION("the last row overflows")
  {
    std::vector<std::int32_t> vals(n_rows, 0);
    vals.back() = int_max;
    REQUIRE_THROWS_AS(evaluate(vals, {}), sirius::invalid_input_exception);
  }
  SECTION("a NULL last row whose payload would overflow raises nothing")
  {
    std::vector<std::int32_t> vals(n_rows, 0);
    std::vector<bool> valids(n_rows, true);
    vals.back()    = int_max;
    valids.back()  = false;
    auto const out = evaluate(vals, valids);
    CHECK(out->view().column(0).null_count() == 1);
    CHECK(copy_valids_to_host(out->view().column(0)) == valids);
  }
  SECTION("overflowing rows of the column outside a sliced batch raise nothing")
  {
    // The batch is a slice with a full tile of overflowing rows after it, where an item past the
    // end of the batch would land if it read the row at its own position.
    constexpr cudf::size_type rows_before = 7;
    constexpr cudf::size_type rows_after  = 1024;
    std::vector<std::int32_t> vals(rows_before + n_rows + rows_after, int_max);
    std::fill_n(vals.begin() + rows_before, n_rows, 0);
    auto col =
      make_bulk_column<std::int32_t>(cudf::data_type{cudf::type_id::INT32}, vals, {}, stream, mr);
    auto const batch = cudf::slice(col->view(), {rows_before, rows_before + n_rows}, stream)[0];
    auto const out   = jit_exec.evaluate(cudf::table_view{{batch}});
    CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
          std::vector<std::int32_t>(n_rows, 1));
  }
}

TEST_CASE("nvrtc_jit - sliced DECIMAL128 and sliced nullable BOOL8 inputs match MATERIALIZE",
          "[expression_evaluator][nvrtc_jit][decimal]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const dec38_2                   = logical_type::make_decimal(38, 2);
  auto const bool_t                    = logical_type::make(type_id::BOOLEAN);
  constexpr cudf::size_type total_rows = 300;
  std::vector<__int128_t> dec_vals(total_rows);
  std::vector<std::uint8_t> bool_vals(total_rows);
  std::vector<bool> bool_valids(total_rows);
  for (cudf::size_type i = 0; i < total_rows; ++i) {
    dec_vals[i]    = static_cast<__int128_t>(i) * 1'000'000'000'000LL - 50'000;
    bool_vals[i]   = static_cast<std::uint8_t>(i % 3 == 0);
    bool_valids[i] = (i % 7) != 0;
  }
  auto col_dec = make_bulk_column<__int128_t>(
    cudf::data_type{cudf::type_id::DECIMAL128, -2}, dec_vals, {}, stream, mr);
  auto col_bool = make_bulk_column<std::uint8_t>(
    cudf::data_type{cudf::type_id::BOOL8}, bool_vals, bool_valids, stream, mr);
  // Offset 37 is neither word- nor byte-group aligned, so the mask bit offset is exercised.
  auto const sliced_dec  = cudf::slice(col_dec->view(), {37, 263}, stream)[0];
  auto const sliced_bool = cudf::slice(col_bool->view(), {37, 263}, stream)[0];
  cudf::table_view tv{{sliced_dec, sliced_bool}};

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, dec38_2));
    args.push_back(make_dec128_const(125, 38, 2));
    exprs.push_back(make_func(sirius::function_id::add, std::move(args), dec38_2));
  }
  exprs.push_back(make_unary(sirius::ast::unary_op::kind::op_not, make_ref_typed(1, bool_t)));
  {
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back(
      sirius::ast::case_expr::when_then{make_ref_typed(1, bool_t), make_ref_typed(0, dec38_2)});
    exprs.push_back(std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), make_dec128_const(0, 38, 2), dec38_2}));
  }

  exp_executor mat_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto mat_out = mat_exec.evaluate(tv);
  auto jit_out = jit_exec.evaluate(tv);
  expect_tables_equal(jit_out->view(), mat_out->view());
  CHECK(jit_out->view().column(1).null_count() == sliced_bool.null_count());
}
