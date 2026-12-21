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
 * @file test_nvrtc_casts.cpp
 * @brief `NVRTC_JIT` CAST and TRY_CAST between numeric, BOOLEAN, DECIMAL, HUGEINT and temporal
 * types, checked against `MATERIALIZE` and against DuckDB's scalar cast operators.
 */

// test
#include "ast_test_support.hpp"
#include "c_api/plan_internal.hpp"
#include "planner/prepared_expression_lowering.hpp"

#include <catch.hpp>
#include <utils/cudf_column_builders.hpp>
#include <utils/expression_evaluator_test_utils.hpp>

// sirius
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <expression/ast/cast.hpp>
#include <expression/ast/node.hpp>
#include <expression/function_id.hpp>
#include <expression_evaluator/expression_evaluator.hpp>
#include <expression_evaluator/nvrtc/translation_context.hpp>
#include <helper/logical_type.hpp>
#include <sirius/exception.hpp>

// cudf, etc.
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda_runtime_api.h>

// duckdb: the scalar cast operators the NVRTC cast tests use as their oracle
#include <duckdb/common/hugeint.hpp>
#include <duckdb/common/operator/cast_operators.hpp>
#include <duckdb/common/operator/decimal_cast_operators.hpp>
#include <duckdb/common/types/timestamp.hpp>
#include <duckdb/function/cast/default_casts.hpp>

// standard library
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

using namespace sirius::expr_test;
using sirius::logical_type;
using sirius::type_id;
using sirius::test::make_bulk_column;

TEST_CASE(
  "nvrtc_jit - checked CAST and TRY_CAST across numeric, boolean, decimal, and temporal types",
  "[expression_evaluator][nvrtc_jit][ticket8][cast]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  SECTION("carrier_restore and valid semantic casts match MATERIALIZE")
  {
    // Col 0: INT16 carrier for DATE
    // Col 1: INT32
    // Col 2: DOUBLE
    // Col 3: DECIMAL64(18, 2)
    std::vector<std::int16_t> c0 = {0, 18000, -100};
    std::vector<std::int32_t> c1 = {0, 42, -7};
    std::vector<double> c2       = {0.0, 12.5, -3.25};
    std::vector<std::int64_t> c3 = {0, 1250, -375};

    auto col0 = make_carrier_column(*space, cudf::data_type{cudf::type_id::INT16}, c0);
    auto col1 = make_carrier_column(*space, cudf::data_type{cudf::type_id::INT32}, c1);
    auto col2 = make_carrier_column(*space, cudf::data_type{cudf::type_id::FLOAT64}, c2);
    auto col3 = make_bulk_column<std::int64_t>(
      cudf::data_type{cudf::type_id::DECIMAL64, -2}, c3, {}, stream, mr);

    cudf::table_view tv{{col0->view(), col1->view(), col2->view(), col3->view()}};

    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    // 0: carrier_restore INT16 -> DATE
    exprs.push_back(
      std::make_unique<ast_node>(sirius::ast::cast{make_ref(0),
                                                   logical_type::make(type_id::DATE),
                                                   /*try_cast=*/false,
                                                   sirius::ast::cast_kind::carrier_restore}));
    // 1: semantic INT32 -> BIGINT
    exprs.push_back(make_cast(make_ref_typed(1, logical_type::make(type_id::INTEGER)),
                              logical_type::make(type_id::BIGINT),
                              false));
    // 2: semantic INT32 -> DOUBLE
    exprs.push_back(make_cast(make_ref_typed(1, logical_type::make(type_id::INTEGER)),
                              logical_type::make(type_id::DOUBLE),
                              false));
    // 3: semantic INT32 -> BOOLEAN
    exprs.push_back(make_cast(make_ref_typed(1, logical_type::make(type_id::INTEGER)),
                              logical_type::make(type_id::BOOLEAN),
                              false));
    // 4: semantic INT32 -> DECIMAL(9, 2)
    exprs.push_back(make_cast(make_ref_typed(1, logical_type::make(type_id::INTEGER)),
                              logical_type::make_decimal(9, 2),
                              false));
    // 5: semantic DECIMAL(18, 2) -> DECIMAL(18, 4) (scale up)
    exprs.push_back(make_cast(make_ref_typed(3, logical_type::make_decimal(18, 2)),
                              logical_type::make_decimal(18, 4),
                              false));
    // 6: semantic DECIMAL(18, 2) -> DOUBLE
    exprs.push_back(make_cast(make_ref_typed(3, logical_type::make_decimal(18, 2)),
                              logical_type::make(type_id::DOUBLE),
                              false));
    // 7: semantic DOUBLE -> DECIMAL(18, 2)
    exprs.push_back(make_cast(make_ref_typed(2, logical_type::make(type_id::DOUBLE)),
                              logical_type::make_decimal(18, 2),
                              false));

    exp_executor mat_exec(exprs, mr, stream, materialize_policy);
    exp_executor jit_exec(exprs, mr, stream, nvrtc_policy);

    auto mat_out = mat_exec.evaluate(tv);
    auto jit_out = jit_exec.evaluate(tv);
    REQUIRE(jit_out->num_columns() == mat_out->num_columns());
    for (cudf::size_type c = 0; c < jit_out->num_columns(); ++c) {
      CAPTURE(c);
      auto const jcol = jit_out->view().column(c);
      auto const mcol = mat_out->view().column(c);
      REQUIRE(jcol.type() == mcol.type());
      CHECK(jcol.null_count() == mcol.null_count());
      auto const elem_size = cudf::size_of(jcol.type());
      std::vector<std::uint8_t> jbytes(3 * elem_size);
      std::vector<std::uint8_t> mbytes(3 * elem_size);
      REQUIRE(cudaMemcpy(
                jbytes.data(), jcol.head<std::uint8_t>(), jbytes.size(), cudaMemcpyDeviceToHost) ==
              cudaSuccess);
      REQUIRE(cudaMemcpy(
                mbytes.data(), mcol.head<std::uint8_t>(), mbytes.size(), cudaMemcpyDeviceToHost) ==
              cudaSuccess);
      CHECK(jbytes == mbytes);
    }
  }

  SECTION("TRY_CAST turns only its own conversion failure into NULL")
  {
    auto const int_t             = logical_type::make(type_id::INTEGER);
    auto const smallint_t        = logical_type::make(type_id::SMALLINT);
    auto const try_cast_x_plus_1 = [&] {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, int_t));
      args.push_back(make_int_const(1));
      return make_cast(make_func(sirius::function_id::add, std::move(args), int_t),
                       smallint_t,
                       /*try_cast=*/true);
    };
    auto const evaluate = [&](std::vector<std::int32_t> const& vals,
                              std::vector<bool> const& valids) {
      auto batch = make_int32_batch_with_nulls(*space, vals, valids);
      auto ro    = batch->to_read_only();
      auto tv    = ro.get_data()->cast<gpu_table_representation>().get_table_view();
      auto expr  = try_cast_x_plus_1();
      exp_executor exec(*expr, mr, stream, nvrtc_policy);
      return exec.evaluate(tv);
    };

    // TRY_CAST(x + 1 AS SMALLINT): 40000 + 1 does not fit SMALLINT and becomes NULL, and a NULL
    // input stays NULL.
    auto const out = evaluate({40000, 2, 0}, {true, true, false});
    CHECK(copy_valids_to_host(out->view().column(0)) == std::vector<bool>{false, true, false});
    CHECK(copy_column_to_host<std::int16_t>(out->view().column(0))[1] == 3);

    // The overflow of x + 1 belongs to the TRY_CAST's input, which DuckDB still raises, so the
    // error names the addition and not the cast.
    REQUIRE_THROWS_WITH(
      evaluate({std::numeric_limits<std::int32_t>::max(), 2, 0}, {true, true, false}),
      "[expression_evaluator]: Overflow in NVRTC evaluation of INTEGER + INTEGER -> INTEGER");
  }

  SECTION("checked integer, float, and decimal CAST overflow throws and TRY_CAST returns NULL")
  {
    auto const int_t     = logical_type::make(type_id::INTEGER);
    auto const tinyint_t = logical_type::make(type_id::TINYINT);
    auto const uint_t    = logical_type::make(type_id::UINTEGER);
    auto const dec4_2    = logical_type::make_decimal(5, 2);  // max 999.99

    // Input INT32: {42, 200, -5}
    //   - CAST to TINYINT: 200 overflows!
    //   - CAST to UINTEGER: -5 overflows!
    //   - CAST to DECIMAL(5, 2): 42 -> 4200, 200 -> 20000, -5 -> -500 (all fit), but 1000
    //   overflows!
    auto batch = make_int32_batch_with_nulls(*space, {42, 200, -5, 1000}, {true, true, true, true});
    auto ro    = batch->to_read_only();
    auto tv    = ro.get_data()->cast<gpu_table_representation>().get_table_view();

    // 1. Strict CAST to TINYINT throws
    {
      auto expr = make_cast(make_ref_typed(0, int_t), tinyint_t, /*try_cast=*/false);
      exp_executor exec(*expr, mr, stream, nvrtc_policy);
      REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::invalid_input_exception);
    }

    // 2. Strict CAST to UINTEGER throws on -5
    {
      auto expr = make_cast(make_ref_typed(0, int_t), uint_t, /*try_cast=*/false);
      exp_executor exec(*expr, mr, stream, nvrtc_policy);
      REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::invalid_input_exception);
    }

    // 3. Strict CAST to DECIMAL(5, 2) throws on 1000
    {
      auto expr = make_cast(make_ref_typed(0, int_t), dec4_2, /*try_cast=*/false);
      exp_executor exec(*expr, mr, stream, nvrtc_policy);
      REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::invalid_input_exception);
    }

    // 4. TRY_CAST converts out-of-range rows to NULL without throwing!
    {
      duckdb::vector<std::unique_ptr<ast_node>> try_exprs;
      try_exprs.push_back(make_cast(make_ref_typed(0, int_t), tinyint_t, /*try_cast=*/true));
      try_exprs.push_back(make_cast(make_ref_typed(0, int_t), uint_t, /*try_cast=*/true));
      try_exprs.push_back(make_cast(make_ref_typed(0, int_t), dec4_2, /*try_cast=*/true));

      exp_executor exec(try_exprs, mr, stream, nvrtc_policy);
      auto out = exec.evaluate(tv);
      REQUIRE(out != nullptr);
      REQUIRE(out->num_columns() == 3);

      // Col 0 (TINYINT): {42, NULL, -5, NULL}
      CHECK(out->view().column(0).null_count() == 2);
      CHECK(copy_valids_to_host(out->view().column(0)) ==
            std::vector<bool>{true, false, true, false});
      auto const c0_vals = copy_column_to_host<std::int8_t>(out->view().column(0));
      CHECK(c0_vals[0] == 42);
      CHECK(c0_vals[2] == -5);

      // Col 1 (UINTEGER): {42, 200, NULL, 1000}
      CHECK(out->view().column(1).null_count() == 1);
      CHECK(copy_valids_to_host(out->view().column(1)) ==
            std::vector<bool>{true, true, false, true});
      auto const c1_vals = copy_column_to_host<std::uint32_t>(out->view().column(1));
      CHECK(c1_vals[0] == 42U);
      CHECK(c1_vals[1] == 200U);
      CHECK(c1_vals[3] == 1000U);

      // Col 2 (DECIMAL(5, 2)): {4200, 20000, -500, NULL}
      CHECK(out->view().column(2).null_count() == 1);
      CHECK(copy_valids_to_host(out->view().column(2)) ==
            std::vector<bool>{true, true, true, false});
      auto const c2_vals = copy_column_to_host<std::int32_t>(out->view().column(2));
      CHECK(c2_vals[0] == 4200);
      CHECK(c2_vals[1] == 20000);
      CHECK(c2_vals[2] == -500);
    }

    // 5. Float/Double -> Integer, Float, and Decimal overflow checks and TRY_CAST
    {
      auto const dbl_t           = logical_type::make(type_id::DOUBLE);
      auto const flt_t           = logical_type::make(type_id::FLOAT);
      auto const i64_t           = logical_type::make(type_id::BIGINT);
      auto const u64_t           = logical_type::make(type_id::UBIGINT);
      std::vector<double> d_vals = {
        12.5,
        1e300,                            // overflows FLOAT, BIGINT, DECIMAL(5,2)
        static_cast<double>(1ULL << 63),  // 2^63: exact power of two just above INT64_MAX!
        -1.0                              // negative: overflows UBIGINT!
      };
      auto col_dbl = make_carrier_column(*space, cudf::data_type{cudf::type_id::FLOAT64}, d_vals);
      cudf::table_view d_tv{{col_dbl->view()}};

      // Strict casts throw invalid_input_exception
      {
        auto c_flt = make_cast(make_ref_typed(0, dbl_t), flt_t, false);
        exp_executor ex(*c_flt, mr, stream, nvrtc_policy);
        REQUIRE_THROWS_AS(ex.evaluate(d_tv), sirius::invalid_input_exception);
      }
      {
        auto c_i64 = make_cast(make_ref_typed(0, dbl_t), i64_t, false);
        exp_executor ex(*c_i64, mr, stream, nvrtc_policy);
        REQUIRE_THROWS_AS(ex.evaluate(d_tv), sirius::invalid_input_exception);
      }
      {
        auto c_u64 = make_cast(make_ref_typed(0, dbl_t), u64_t, false);
        exp_executor ex(*c_u64, mr, stream, nvrtc_policy);
        REQUIRE_THROWS_AS(ex.evaluate(d_tv), sirius::invalid_input_exception);
      }

      // TRY_CAST succeeds and turns overflowing elements into NULL
      duckdb::vector<std::unique_ptr<ast_node>> d_try;
      d_try.push_back(make_cast(make_ref_typed(0, dbl_t), flt_t, true));
      d_try.push_back(make_cast(make_ref_typed(0, dbl_t), i64_t, true));
      d_try.push_back(make_cast(make_ref_typed(0, dbl_t), u64_t, true));
      d_try.push_back(make_cast(make_ref_typed(0, dbl_t), dec4_2, true));

      exp_executor d_exec(d_try, mr, stream, nvrtc_policy);
      auto d_out = d_exec.evaluate(d_tv);
      // Col 0 (FLOAT): row 1 (1e300) is NULL
      CHECK(copy_valids_to_host(d_out->view().column(0)) ==
            std::vector<bool>{true, false, true, true});
      // Col 1 (BIGINT): row 1 (1e300) and row 2 (2^63) are NULL
      CHECK(copy_valids_to_host(d_out->view().column(1)) ==
            std::vector<bool>{true, false, false, true});
      CHECK(copy_column_to_host<std::int64_t>(d_out->view().column(1))[0] == 12);
      CHECK(copy_column_to_host<std::int64_t>(d_out->view().column(1))[3] == -1);
      // Col 2 (UBIGINT): row 1 (1e300) and row 3 (-1.0) are NULL; row 2 (2^63) fits UBIGINT!
      CHECK(copy_valids_to_host(d_out->view().column(2)) ==
            std::vector<bool>{true, false, true, false});
      CHECK(copy_column_to_host<std::uint64_t>(d_out->view().column(2))[0] == 12ULL);
      CHECK(copy_column_to_host<std::uint64_t>(d_out->view().column(2))[2] == (1ULL << 63));
      // Col 3 (DECIMAL(5,2)): rows 1 and 2 are NULL
      CHECK(copy_valids_to_host(d_out->view().column(3)) ==
            std::vector<bool>{true, false, false, true});
      CHECK(copy_column_to_host<std::int32_t>(d_out->view().column(3))[0] == 1250);
      CHECK(copy_column_to_host<std::int32_t>(d_out->view().column(3))[3] == -100);
    }

    // 6. DECIMAL -> DECIMAL scale down and DECIMAL -> INT / BOOL casts
    {
      auto const dec18_3 = logical_type::make_decimal(18, 3);
      auto const dec5_1  = logical_type::make_decimal(5, 1);  // max 9999.9 (unscaled 99999)
      auto const bool_t  = logical_type::make(type_id::BOOLEAN);
      // Values at scale 3: 12.345 (12345), -99.900 (-99900), 0.000 (0), 50000.000 (50000000 ->
      // overflows dec5_1)
      auto dec_in    = make_decimal64_batch(*space, 3, {12345, -99900, 0, 50000000});
      auto dec_in_ro = dec_in->to_read_only();
      auto dec_tv    = dec_in_ro.get_data()->cast<gpu_table_representation>().get_table_view();

      auto strict_dec = make_cast(make_ref_typed(0, dec18_3), dec5_1, false);
      exp_executor ex_strict(*strict_dec, mr, stream, nvrtc_policy);
      REQUIRE_THROWS_AS(ex_strict.evaluate(dec_tv), sirius::invalid_input_exception);

      duckdb::vector<std::unique_ptr<ast_node>> dec_exprs;
      dec_exprs.push_back(make_cast(make_ref_typed(0, dec18_3), dec5_1, true));
      dec_exprs.push_back(make_cast(make_ref_typed(0, dec18_3), tinyint_t, true));
      dec_exprs.push_back(make_cast(make_ref_typed(0, dec18_3), bool_t, false));

      exp_executor ex_dec(dec_exprs, mr, stream, nvrtc_policy);
      auto dec_out = ex_dec.evaluate(dec_tv);
      // Col 0 (DECIMAL(5,1)): {123, -999, 0, NULL}
      CHECK(copy_valids_to_host(dec_out->view().column(0)) ==
            std::vector<bool>{true, true, true, false});
      auto const d5_vals = copy_column_to_host<std::int32_t>(dec_out->view().column(0));
      CHECK(d5_vals[0] == 123);
      CHECK(d5_vals[1] == -999);
      CHECK(d5_vals[2] == 0);
      // Col 1 (TINYINT): {12, -100, 0, NULL}; like DuckDB, the cast rounds to the nearest integer.
      CHECK(copy_valids_to_host(dec_out->view().column(1)) ==
            std::vector<bool>{true, true, true, false});
      auto const ti_vals = copy_column_to_host<std::int8_t>(dec_out->view().column(1));
      CHECK(ti_vals[0] == 12);
      CHECK(ti_vals[1] == -100);
      CHECK(ti_vals[2] == 0);
      // Col 2 (BOOLEAN): {1, 1, 0, 1}
      CHECK(copy_bool_column_to_host(dec_out->view().column(2)) ==
            std::vector<std::uint8_t>{1, 1, 0, 1});
    }
  }

  SECTION(
    "temporal CASTs (DATE -> TIMESTAMP and TIMESTAMP_S/MS/NS -> TIMESTAMP_US) under NVRTC_JIT")
  {
    auto const date_t  = logical_type::make(type_id::DATE);
    auto const ts_s_t  = logical_type::make(type_id::TIMESTAMP_SEC);
    auto const ts_ms_t = logical_type::make(type_id::TIMESTAMP_MS);
    auto const ts_us_t = logical_type::make(type_id::TIMESTAMP);
    auto const ts_ns_t = logical_type::make(type_id::TIMESTAMP_NS);

    auto const date_inf = std::numeric_limits<std::int32_t>::max();
    auto const ts_inf   = std::numeric_limits<std::int64_t>::max();

    // 1. DATE -> TIMESTAMP_{S, MS, US, NS} with +/-infinity and finite values
    {
      std::vector<std::int32_t> days = {-date_inf, -1, 0, 18000, date_inf};
      auto col_d                     = make_bulk_column<std::int32_t>(
        cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, days, {}, stream, mr);
      cudf::table_view tv{{col_d->view()}};

      duckdb::vector<std::unique_ptr<ast_node>> exprs;
      exprs.push_back(make_cast(make_ref_typed(0, date_t), ts_s_t, false));
      exprs.push_back(make_cast(make_ref_typed(0, date_t), ts_ms_t, false));
      exprs.push_back(make_cast(make_ref_typed(0, date_t), ts_us_t, false));
      exprs.push_back(make_cast(make_ref_typed(0, date_t), ts_ns_t, false));

      exp_executor mat_exec(exprs, mr, stream, materialize_policy);
      exp_executor jit_exec(exprs, mr, stream, nvrtc_policy);
      auto mat_out = mat_exec.evaluate(tv);
      auto jit_out = jit_exec.evaluate(tv);
      for (cudf::size_type c = 0; c < 4; ++c) {
        CHECK(copy_column_to_host<std::int64_t>(jit_out->view().column(c)) ==
              copy_column_to_host<std::int64_t>(mat_out->view().column(c)));
      }
    }

    // 2. DATE -> TIMESTAMP out-of-range throws on CAST and returns NULL on TRY_CAST
    {
      std::vector<std::int32_t> days = {0, 110'000'000};
      auto col_d                     = make_bulk_column<std::int32_t>(
        cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, days, {}, stream, mr);
      cudf::table_view tv{{col_d->view()}};

      auto strict_cast = make_cast(make_ref_typed(0, date_t), ts_us_t, /*try_cast=*/false);
      exp_executor strict_exec(*strict_cast, mr, stream, nvrtc_policy);
      REQUIRE_THROWS_AS(strict_exec.evaluate(tv), sirius::invalid_input_exception);

      auto try_cast = make_cast(make_ref_typed(0, date_t), ts_us_t, /*try_cast=*/true);
      exp_executor try_exec(*try_cast, mr, stream, nvrtc_policy);
      auto try_out = try_exec.evaluate(tv);
      CHECK(try_out->view().column(0).null_count() == 1);
      CHECK(copy_valids_to_host(try_out->view().column(0)) == std::vector<bool>{true, false});
    }

    // 3. TIMESTAMP_NS -> TIMESTAMP_US rounds ties away from epoch and preserves +/-infinity
    {
      std::vector<std::int64_t> ns_vals = {
        -ts_inf, -1500, -1499, -500, -499, 0, 499, 500, 1499, 1500, ts_inf};
      auto col_ns = make_bulk_column<std::int64_t>(
        cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS}, ns_vals, {}, stream, mr);
      cudf::table_view tv{{col_ns->view()}};

      auto expr = make_cast(make_ref_typed(0, ts_ns_t), ts_us_t, false);
      exp_executor mat_exec(*expr, mr, stream, materialize_policy);
      exp_executor jit_exec(*expr, mr, stream, nvrtc_policy);
      auto mat_out = mat_exec.evaluate(tv);
      auto jit_out = jit_exec.evaluate(tv);
      CHECK(copy_column_to_host<std::int64_t>(jit_out->view().column(0)) ==
            copy_column_to_host<std::int64_t>(mat_out->view().column(0)));
    }

    // 4. TIMESTAMP_S -> TIMESTAMP_US overflow throws on CAST and returns NULL on TRY_CAST
    {
      std::vector<std::int64_t> s_vals = {-ts_inf, 100, ts_inf / 1000000 + 1, ts_inf};
      auto col_s                       = make_bulk_column<std::int64_t>(
        cudf::data_type{cudf::type_id::TIMESTAMP_SECONDS}, s_vals, {}, stream, mr);
      cudf::table_view tv{{col_s->view()}};

      auto strict_cast = make_cast(make_ref_typed(0, ts_s_t), ts_us_t, /*try_cast=*/false);
      exp_executor strict_exec(*strict_cast, mr, stream, nvrtc_policy);
      REQUIRE_THROWS_AS(strict_exec.evaluate(tv), sirius::invalid_input_exception);

      auto try_cast = make_cast(make_ref_typed(0, ts_s_t), ts_us_t, /*try_cast=*/true);
      exp_executor try_exec(*try_cast, mr, stream, nvrtc_policy);
      auto try_out = try_exec.evaluate(tv);
      CHECK(try_out->view().column(0).null_count() == 1);
      CHECK(copy_valids_to_host(try_out->view().column(0)) ==
            std::vector<bool>{true, true, false, true});
      auto const out_vals = copy_column_to_host<std::int64_t>(try_out->view().column(0));
      CHECK(out_vals[0] == -ts_inf);
      CHECK(out_vals[1] == 100'000'000LL);
      CHECK(out_vals[3] == ts_inf);
    }

    // 5. TIMESTAMP_NS -> DATE takes the date of the value rounded to microseconds
    {
      constexpr std::int64_t ns_per_day = 86'400'000'000'000LL;
      auto const date_inf               = std::numeric_limits<std::int32_t>::max();
      std::vector<std::int64_t> ns_vals = {ns_per_day - 501,
                                           ns_per_day - 500,
                                           -499,
                                           -500,
                                           -ns_per_day - 499,
                                           -ns_per_day - 500,
                                           ts_inf,
                                           -ts_inf};
      auto col_ns                       = make_bulk_column<std::int64_t>(
        cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS}, ns_vals, {}, stream, mr);
      cudf::table_view tv{{col_ns->view()}};

      auto expr = make_cast(make_ref_typed(0, ts_ns_t), logical_type::make(type_id::DATE), false);
      exp_executor jit_exec(*expr, mr, stream, nvrtc_policy);
      auto const out = jit_exec.evaluate(tv);
      CHECK(out->view().column(0).null_count() == 0);
      CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
            std::vector<std::int32_t>{0, 1, 0, -1, -1, -2, date_inf, -date_inf});
    }
  }
}

TEST_CASE("nvrtc_jit - FLOAT/DOUBLE to integer casts round to nearest even like DuckDB",
          "[expression_evaluator][nvrtc_jit][cast]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const dbl_t     = logical_type::make(type_id::DOUBLE);
  auto const flt_t     = logical_type::make(type_id::FLOAT);
  auto const int_t     = logical_type::make(type_id::INTEGER);
  auto const bigint_t  = logical_type::make(type_id::BIGINT);
  auto const tinyint_t = logical_type::make(type_id::TINYINT);

  SECTION("DOUBLE -> INTEGER and FLOAT -> BIGINT: rounded values match MATERIALIZE and DuckDB")
  {
    std::vector<double> d_vals = {12.7, -2.5, 2.5, 3.5, -12.7, 0.49999, -0.5, 1e9 + 0.5};
    std::vector<float> f_vals  = {12.7f, -2.5f, 2.5f, 3.5f, -12.7f, 0.49999f, -0.5f, 1024.5f};
    auto col_d =
      make_bulk_column<double>(cudf::data_type{cudf::type_id::FLOAT64}, d_vals, {}, stream, mr);
    auto col_f =
      make_bulk_column<float>(cudf::data_type{cudf::type_id::FLOAT32}, f_vals, {}, stream, mr);
    cudf::table_view tv{{col_d->view(), col_f->view()}};

    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    exprs.push_back(make_cast(make_ref_typed(0, dbl_t), int_t, false));
    exprs.push_back(make_cast(make_ref_typed(1, flt_t), bigint_t, false));

    exp_executor mat_exec(exprs, mr, stream, materialize_policy);
    exp_executor jit_exec(exprs, mr, stream, nvrtc_policy);
    auto mat_out = mat_exec.evaluate(tv);
    auto jit_out = jit_exec.evaluate(tv);
    expect_tables_equal(jit_out->view(), mat_out->view());

    // DuckDB: SELECT CAST(x AS INTEGER) -> 13, -2, 2, 4, -13, 0, 0, 1000000000
    CHECK(copy_column_to_host<std::int32_t>(jit_out->view().column(0)) ==
          std::vector<std::int32_t>{13, -2, 2, 4, -13, 0, 0, 1'000'000'000});
    CHECK(copy_column_to_host<std::int64_t>(jit_out->view().column(1)) ==
          std::vector<std::int64_t>{13, -2, 2, 4, -13, 0, 0, 1024});
  }

  SECTION("the rounded value decides the range check")
  {
    // 2147483647.5 rounds to 2^31 (overflow); -2147483648.5 rounds to -2^31 (fits, ties to
    // even); 127.6 rounds to 128 (TINYINT overflow); -128.4 rounds to -128 (fits).
    std::vector<double> d_vals = {2147483647.5, -2147483648.5, 127.6, -128.4};
    auto col_d =
      make_bulk_column<double>(cudf::data_type{cudf::type_id::FLOAT64}, d_vals, {}, stream, mr);
    cudf::table_view tv{{col_d->view()}};

    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    exprs.push_back(make_cast(make_ref_typed(0, dbl_t), int_t, true));
    exprs.push_back(make_cast(make_ref_typed(0, dbl_t), tinyint_t, true));
    exp_executor jit_exec(exprs, mr, stream, nvrtc_policy);
    auto out = jit_exec.evaluate(tv);
    CHECK(copy_valids_to_host(out->view().column(0)) == std::vector<bool>{false, true, true, true});
    auto const ints = copy_column_to_host<std::int32_t>(out->view().column(0));
    CHECK(ints[1] == std::numeric_limits<std::int32_t>::min());
    CHECK(ints[2] == 128);
    CHECK(ints[3] == -128);
    CHECK(copy_valids_to_host(out->view().column(1)) ==
          std::vector<bool>{false, false, false, true});
    CHECK(copy_column_to_host<std::int8_t>(out->view().column(1))[3] == -128);

    auto strict = make_cast(make_ref_typed(0, dbl_t), int_t, false);
    exp_executor strict_exec(*strict, mr, stream, nvrtc_policy);
    REQUIRE_THROWS_AS(strict_exec.evaluate(tv), sirius::invalid_input_exception);
  }
}

TEST_CASE(
  "nvrtc_jit - every timestamp precision decrease rounds half away from the epoch like DuckDB",
  "[expression_evaluator][nvrtc_jit][cast]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const ts_s_t  = logical_type::make(type_id::TIMESTAMP_SEC);
  auto const ts_ms_t = logical_type::make(type_id::TIMESTAMP_MS);
  auto const ts_us_t = logical_type::make(type_id::TIMESTAMP);
  auto const ts_ns_t = logical_type::make(type_id::TIMESTAMP_NS);
  auto const ts_inf  = std::numeric_limits<std::int64_t>::max();

  // DuckDB's TryCastTimestampBase: value / (scale / 2), +-1 away from zero, / 2.
  std::vector<std::int64_t> us_vals = {
    -1500, -1499, -500, -499, 0, 499, 500, 1499, 1500, -ts_inf, ts_inf};
  std::vector<std::int64_t> ns_vals = {
    -1'500'000'000, 499'999'999, 500'000'000, -500'000'000, 1, ts_inf, -ts_inf, 0, 0, 0, 0};
  auto col_us = make_bulk_column<std::int64_t>(
    cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, us_vals, {}, stream, mr);
  auto col_ns = make_bulk_column<std::int64_t>(
    cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS}, ns_vals, {}, stream, mr);
  cudf::table_view tv{{col_us->view(), col_ns->view()}};

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  exprs.push_back(make_cast(make_ref_typed(0, ts_us_t), ts_ms_t, false));
  exprs.push_back(make_cast(make_ref_typed(0, ts_us_t), ts_s_t, false));
  exprs.push_back(make_cast(make_ref_typed(1, ts_ns_t), ts_s_t, false));
  exprs.push_back(make_cast(make_ref_typed(1, ts_ns_t), ts_ms_t, false));

  exp_executor jit_exec(exprs, mr, stream, nvrtc_policy);
  auto out = jit_exec.evaluate(tv);
  CHECK(copy_column_to_host<std::int64_t>(out->view().column(0)) ==
        std::vector<std::int64_t>{-2, -1, -1, 0, 0, 0, 1, 1, 2, -ts_inf, ts_inf});
  CHECK(copy_column_to_host<std::int64_t>(out->view().column(1)) ==
        std::vector<std::int64_t>{0, 0, 0, 0, 0, 0, 0, 0, 0, -ts_inf, ts_inf});
  CHECK(copy_column_to_host<std::int64_t>(out->view().column(2)) ==
        std::vector<std::int64_t>{-2, 0, 1, -1, 0, ts_inf, -ts_inf, 0, 0, 0, 0});
  CHECK(copy_column_to_host<std::int64_t>(out->view().column(3)) ==
        std::vector<std::int64_t>{-1500, 500, 500, -500, 0, ts_inf, -ts_inf, 0, 0, 0, 0});
}

//===----------NVRTC numeric and temporal casts against DuckDB's own cast operators----------===//
namespace {

// DuckDB's scalar cast operators, called on the host: the oracle of the NVRTC cast tests below.
namespace duckdb_oracle {

[[nodiscard]] __int128_t from_hugeint(duckdb::hugeint_t v)
{
  return static_cast<__int128_t>(
    (static_cast<unsigned __int128>(static_cast<std::uint64_t>(v.upper)) << 64) | v.lower);
}

// TRY_CAST(value AS DECIMAL(precision, scale)): the DECIMAL's integer, or nothing where DuckDB
// fails.
template <typename Float>
[[nodiscard]] std::optional<__int128_t> float_to_decimal(Float value, int precision, int scale)
{
  std::string error;
  duckdb::CastParameters parameters{false, &error};
  auto const width  = static_cast<std::uint8_t>(precision);
  auto const digits = static_cast<std::uint8_t>(scale);
  auto const cast   = [&]<typename Rep>(Rep result) -> std::optional<__int128_t> {
    if (!duckdb::TryCastToDecimal::Operation(value, result, parameters, width, digits)) {
      return std::nullopt;
    }
    if constexpr (std::is_same_v<Rep, duckdb::hugeint_t>) {
      return from_hugeint(result);
    } else {
      return static_cast<__int128_t>(result);
    }
  };
  if (precision <= 9) { return cast(std::int32_t{}); }
  if (precision <= 18) { return cast(std::int64_t{}); }
  return cast(duckdb::hugeint_t{});
}

// TRY_CAST(value AS HUGEINT).
template <typename Float>
[[nodiscard]] std::optional<__int128_t> float_to_hugeint(Float value)
{
  duckdb::hugeint_t result{};
  if (!duckdb::TryCast::Operation(value, result, false)) { return std::nullopt; }
  return from_hugeint(result);
}

// TRY_CAST of a timestamp of type Src, given in its own ticks, to the precision of Dst.
template <typename Src, typename Dst>
[[nodiscard]] std::optional<std::int64_t> timestamp(std::int64_t ticks)
{
  Dst result{};
  if (!duckdb::TryCast::Operation(Src{ticks}, result, false)) { return std::nullopt; }
  return result.value;
}

}  // namespace duckdb_oracle

// 10^exponent for 0 <= exponent <= 38.
[[nodiscard]] __int128_t int128_pow10(int exponent)
{
  __int128_t value = 1;
  for (int i = 0; i < exponent; ++i) {
    value *= 10;
  }
  return value;
}

// unscaled / 10^scale as decimal text, which std::from_chars converts with correct rounding.
[[nodiscard]] std::string decimal_text(__int128_t unscaled, int scale)
{
  auto magnitude = unscaled < 0 ? -static_cast<unsigned __int128>(unscaled)
                                : static_cast<unsigned __int128>(unscaled);
  std::string digits;
  do {
    digits.push_back(static_cast<char>('0' + static_cast<int>(magnitude % 10)));
    magnitude /= 10;
  } while (magnitude != 0);
  if (unscaled < 0) { digits.push_back('-'); }
  std::reverse(digits.begin(), digits.end());
  return digits + "e-" + std::to_string(scale);
}

template <typename Float>
[[nodiscard]] Float nearest_float(std::string const& text)
{
  Float value{};
  auto const [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (error != std::errc{} || end != text.data() + text.size()) {
    FAIL("std::from_chars rejected " << text);
  }
  return value;
}

// floor(a * b * 2^e) for the e that gives the product target_bits bits (at most 127).
[[nodiscard]] __int128_t product_of_bit_length(std::uint64_t a,
                                               unsigned __int128 b,
                                               int target_bits)
{
  auto const low = static_cast<unsigned __int128>(a) * static_cast<std::uint64_t>(b);
  auto const high =
    static_cast<unsigned __int128>(a) * static_cast<std::uint64_t>(b >> 64) + (low >> 64);
  // The product is high * 2^64 + the low 64 bits of `low`.
  auto const low_limb    = static_cast<std::uint64_t>(low);
  auto const high_top    = static_cast<std::uint64_t>(high >> 64);
  int const high_length  = high_top != 0 ? 64 + std::bit_width(high_top)
                                         : std::bit_width(static_cast<std::uint64_t>(high));
  int const length       = high != 0 ? 64 + high_length : std::bit_width(low_limb);
  int const right_shift  = length - target_bits;
  unsigned __int128 bits = 0;
  if (right_shift <= 0) {
    bits = ((high << 64) | low_limb) << -right_shift;
  } else if (right_shift >= 64) {
    bits = high >> (right_shift - 64);
  } else {
    bits = (high << (64 - right_shift)) | (low_limb >> right_shift);
  }
  return static_cast<__int128_t>(bits);
}

template <typename Float>
[[nodiscard]] auto float_bits(Float value)
{
  using bits = std::conditional_t<sizeof(Float) == 4, std::uint32_t, std::uint64_t>;
  return std::bit_cast<bits>(value);
}

}  // namespace

TEST_CASE("nvrtc_jit - CAST(DECIMAL AS DOUBLE or FLOAT) is the value nearest to the exact decimal",
          "[expression_evaluator][nvrtc_jit][decimal][cast]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const nvrtc = nvrtc_policy;
  auto const dbl_t = logical_type::make(type_id::DOUBLE);
  auto const flt_t = logical_type::make(type_id::FLOAT);
  std::mt19937_64 rng{20261123};

  // Evaluates CAST(column AS DOUBLE) and CAST(column AS FLOAT) in one kernel.
  auto const evaluate =
    [&]<typename Rep>(
      std::vector<Rep> const& values, cudf::type_id carrier, int precision, int scale) {
      auto col = make_bulk_column<Rep>(cudf::data_type{carrier, -scale}, values, {}, stream, mr);
      cudf::table_view const tv{{col->view()}};
      auto const source = logical_type::make_decimal(precision, scale);
      duckdb::vector<std::unique_ptr<ast_node>> exprs;
      exprs.push_back(make_cast(make_ref_typed(0, source), dbl_t, false));
      exprs.push_back(make_cast(make_ref_typed(0, source), flt_t, false));
      std::array<sirius::ast::node const*, 2> const in = {exprs[0].get(), exprs[1].get()};
      auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
      REQUIRE(plan.has_value());
      REQUIRE(plan->is_direct());
      exp_executor exec(exprs, mr, stream, nvrtc);
      auto const out = exec.evaluate(tv);
      return std::pair{copy_column_to_host<double>(out->view().column(0)),
                       copy_column_to_host<float>(out->view().column(1))};
    };

  SECTION("every scale of every carrier, at the declared precisions that select each code path")
  {
    // The payloads hold every bit length of the carrier, the bounds of the integers a FLOAT and a
    // DOUBLE hold exactly, multiples of 10^scale and their neighbors, and, for a random odd
    // integer m of 25 and of 54 bits, the integers at and next to m * 2^k * 10^scale: their
    // quotients lie at and next to the middle of two neighboring FLOATs or DOUBLEs, where a
    // conversion that rounds twice goes wrong.
    auto const payloads = [&]<typename Rep>(int scale, __int128_t bound, bool with_lowest) {
      int const bits         = static_cast<int>(sizeof(Rep)) * 8;
      __int128_t const pow10 = int128_pow10(scale);
      std::vector<__int128_t> magnitudes{0,
                                         1,
                                         5,
                                         pow10 - 1,
                                         pow10,
                                         pow10 + 1,
                                         (__int128_t{1} << 24) - 1,
                                         __int128_t{1} << 24,
                                         (__int128_t{1} << 24) + 1,
                                         (__int128_t{1} << 53) - 1,
                                         __int128_t{1} << 53,
                                         (__int128_t{1} << 53) + 1,
                                         47959521,
                                         455579121,
                                         bound};
      unsigned __int128 pow5 = 1;
      for (int i = 0; i < scale; ++i) {
        pow5 *= 5;
      }
      for (int i = 0; i < 256; ++i) {
        auto const wide = (static_cast<unsigned __int128>(rng()) << 64) | rng();
        magnitudes.push_back(static_cast<__int128_t>(wide >> (128 - 1 - (i % (bits - 1)))));
        for (int const significand_bits : {24, 53}) {
          std::uint64_t const odd =
            ((rng() >> (64 - significand_bits)) | (std::uint64_t{1} << (significand_bits - 1))) *
              2 +
            1;
          __int128_t const middle =
            product_of_bit_length(odd, pow5, 1 + static_cast<int>(rng() % (bits - 1)));
          magnitudes.insert(magnitudes.end(), {middle - 1, middle, middle + 1});
        }
      }
      std::vector<Rep> values;
      for (__int128_t const magnitude : magnitudes) {
        if (magnitude < 0 || magnitude > bound) { continue; }
        values.push_back(static_cast<Rep>(magnitude));
        if (magnitude != 0) { values.push_back(static_cast<Rep>(-magnitude)); }
      }
      if (with_lowest) { values.push_back(std::numeric_limits<Rep>::min()); }
      return values;
    };
    // `within_precision` keeps the payloads inside the declared precision, which the cast trusts
    // where that precision alone makes the integer exact in the destination type.
    auto const check = [&]<typename Rep>(
                         cudf::type_id carrier, int precision, bool within_precision) {
      for (int scale = 0; scale <= precision; ++scale) {
        CAPTURE(precision, scale);
        __int128_t const bound = within_precision
                                   ? int128_pow10(precision) - 1
                                   : static_cast<__int128_t>(std::numeric_limits<Rep>::max());
        auto const values      = payloads.template operator()<Rep>(scale, bound, !within_precision);
        auto const [doubles, floats] =
          evaluate.template operator()<Rep>(values, carrier, precision, scale);
        std::size_t wrong = 0;
        for (std::size_t row = 0; row < values.size(); ++row) {
          auto const text              = decimal_text(values[row], scale);
          double const expected_double = nearest_float<double>(text);
          float const expected_float   = nearest_float<float>(text);
          if (float_bits(doubles[row]) != float_bits(expected_double) ||
              float_bits(floats[row]) != float_bits(expected_float)) {
            if (++wrong <= 5) {
              UNSCOPED_INFO(text << ": DOUBLE " << doubles[row] << " expected " << expected_double
                                 << ", FLOAT " << floats[row] << " expected " << expected_float);
            }
          }
        }
        CHECK(wrong == 0);
      }
    };
    // The precision of the carrier: nothing about the integer is known in advance.
    check.template operator()<std::int32_t>(cudf::type_id::DECIMAL32, 9, false);
    check.template operator()<std::int64_t>(cudf::type_id::DECIMAL64, 18, false);
    check.template operator()<__int128_t>(cudf::type_id::DECIMAL128, 38, false);
    // 7 and 15 digits are exact in a FLOAT and in a DOUBLE.
    check.template operator()<std::int32_t>(cudf::type_id::DECIMAL32, 7, true);
    check.template operator()<std::int64_t>(cudf::type_id::DECIMAL64, 15, true);
  }
}

TEST_CASE(
  "nvrtc_jit - CAST(FLOAT or DOUBLE AS DECIMAL) rounds half away from zero and checks the "
  "rounded value like DuckDB",
  "[expression_evaluator][nvrtc_jit][decimal][cast][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const nvrtc = nvrtc_policy;
  struct decimal_type {
    int precision;
    int scale;
  };
  auto const download = [](cudf::column_view const& column) {
    auto const as = [&]<typename T>() {
      auto const host = copy_column_to_host<T>(column);
      return std::vector<__int128_t>(host.begin(), host.end());
    };
    switch (cudf::size_of(column.type())) {
      case 4: return as.template operator()<std::int32_t>();
      case 8: return as.template operator()<std::int64_t>();
      default: return as.template operator()<__int128_t>();
    }
  };
  // Evaluates TRY_CAST(column AS target) for every target in one kernel and requires DuckDB's
  // value or NULL in every row.
  auto const check = [&]<typename Float>(std::vector<Float> const& values,
                                         std::vector<decimal_type> const& targets) {
    auto const source_id = sizeof(Float) == 4 ? cudf::type_id::FLOAT32 : cudf::type_id::FLOAT64;
    auto const source = logical_type::make(sizeof(Float) == 4 ? type_id::FLOAT : type_id::DOUBLE);
    auto col          = make_bulk_column<Float>(cudf::data_type{source_id}, values, {}, stream, mr);
    cudf::table_view const tv{{col->view()}};
    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    for (auto const& target : targets) {
      exprs.push_back(make_cast(make_ref_typed(0, source),
                                logical_type::make_decimal(target.precision, target.scale),
                                /*try_cast=*/true));
    }
    exp_executor exec(exprs, mr, stream, nvrtc);
    auto const out = exec.evaluate(tv);
    for (std::size_t index = 0; index < targets.size(); ++index) {
      auto const [precision, scale] = targets[index];
      CAPTURE(precision, scale);
      auto const column = out->view().column(static_cast<cudf::size_type>(index));
      auto const valids = copy_valids_to_host(column);
      auto const result = download(column);
      std::size_t wrong = 0;
      for (std::size_t row = 0; row < values.size(); ++row) {
        auto const expected = duckdb_oracle::float_to_decimal(values[row], precision, scale);
        if (valids[row] != expected.has_value() || (expected && result[row] != *expected)) {
          if (++wrong <= 5) {
            UNSCOPED_INFO("row " << row << " (" << values[row] << "): valid " << valids[row]
                                 << ", DuckDB valid " << expected.has_value());
          }
        }
      }
      CHECK(wrong == 0);
    }
  };

  SECTION("ties and fractions")
  {
    std::vector<double> const values{
      0.5, 1.5, 2.5, 2.7, -1.5, -2.7, 3.5, -0.5, 0.49999999999999994};
    check(values, {{9, 0}});
    // 99.995 as a FLOAT is 99.99500274658203, which rounds up at scale 2.
    check(std::vector<float>{99.995F, -99.995F, 0.5F, 1.5F, 2.5F, 16777216.0F}, {{9, 2}, {18, 0}});
  }

  SECTION("random values, at scales on both sides of the last exact power of ten")
  {
    std::mt19937_64 rng{20261124};
    std::vector<double> doubles{-1003.0090270812437, 0.0, -0.0};
    std::vector<float> floats{0.0F, -0.0F};
    for (int i = 0; i < 4096; ++i) {
      // A few decimals around a magnitude up to 10^12, and a neighbor of a rounding tie.
      double const value =
        static_cast<double>(static_cast<std::int64_t>(rng()) >> (12 + i % 40)) / 1000.0;
      doubles.push_back(value);
      doubles.push_back(
        std::nextafter(std::round(value) + 0.5, (i & 1) != 0 ? HUGE_VAL : -HUGE_VAL));
      floats.push_back(static_cast<float>(value));
    }
    check(doubles, {{18, 2}, {38, 2}, {38, 22}, {38, 23}, {38, 24}, {38, 25}, {38, 30}});
    check(floats, {{18, 2}, {38, 22}, {38, 25}, {38, 30}});
  }

  SECTION("the multiplier of every scale is the double DuckDB multiplies by")
  {
    // 1.0 at scale s converts to the integer value of the double 10^s, which only the double
    // nearest to 10^s gives; a multiplier one ulp off shows in the last digits.
    std::vector<decimal_type> targets;
    for (int scale = 0; scale <= 37; ++scale) {
      targets.push_back({38, scale});
    }
    check(std::vector<double>{1.0, -1.0, 3.0, 0.1}, targets);
    check(std::vector<double>{0.5, -0.5, 0.25, 0.1}, {{38, 38}});
  }

  SECTION("the limit of every precision is the double DuckDB compares with")
  {
    // For each precision p, 10^p fails and the largest double below it converts. Where a double
    // of that size still has a fraction, 10^p - 0.5 rounds up to 10^p and fails too, and the
    // double below it converts.
    std::vector<double> values{std::numeric_limits<double>::quiet_NaN(),
                               std::numeric_limits<double>::infinity(),
                               -std::numeric_limits<double>::infinity(),
                               999999999.5,
                               999999999.4999999,
                               -999999999.5,
                               9.99999999999999789e37};
    std::vector<decimal_type> targets;
    for (int precision = 5; precision <= 38; ++precision) {
      targets.push_back({precision, 0});
      double const limit = nearest_float<double>("1e" + std::to_string(precision));
      for (double const v : {limit, std::nextafter(limit, 0.0), std::nextafter(limit, HUGE_VAL)}) {
        values.push_back(v);
        values.push_back(-v);
      }
      if (precision <= 15) {
        values.push_back(limit - 0.5);
        values.push_back(std::nextafter(limit - 0.5, 0.0));
        values.push_back(0.5 - limit);
      }
    }
    check(values, targets);
  }
}

TEST_CASE("nvrtc_jit - HUGEINT casts are integer casts like DuckDB's",
          "[expression_evaluator][nvrtc_jit][hugeint][cast][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const nvrtc     = nvrtc_policy;
  auto const hugeint_t = logical_type::make(type_id::HUGEINT);
  cudf::data_type const hugeint_column{cudf::type_id::DECIMAL128, 0};
  // Evaluates @p expr on the GPU as one kernel.
  auto const evaluate = [&](ast_node const& expr, cudf::table_view const& tv) {
    std::array<sirius::ast::node const*, 1> const in = {&expr};
    auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
    REQUIRE(plan.has_value());
    REQUIRE(plan->is_direct());
    exp_executor exec(expr, mr, stream, nvrtc);
    return exec.evaluate(tv);
  };

  SECTION("FLOAT and DOUBLE round to nearest even and fit in [-2^127, 2^127)")
  {
    double const two_pow_127 = std::ldexp(1.0, 127);
    std::vector<double> const doubles{0.5,
                                      1.5,
                                      2.5,
                                      2.7,
                                      3.5,
                                      -1.5,
                                      -2.7,
                                      1e38,
                                      1.0000000000000002e38,
                                      1.5e38,
                                      -1.5e38,
                                      1.7e38,
                                      -1.7e38,
                                      std::nextafter(two_pow_127, 0.0),
                                      -std::nextafter(two_pow_127, 0.0),
                                      two_pow_127,
                                      -two_pow_127,
                                      1.8e38,
                                      -1.8e38,
                                      std::numeric_limits<double>::quiet_NaN(),
                                      std::numeric_limits<double>::infinity(),
                                      -std::numeric_limits<double>::infinity()};
    auto const check = [&]<typename Float>(std::vector<Float> const& values) {
      auto const source_id = sizeof(Float) == 4 ? cudf::type_id::FLOAT32 : cudf::type_id::FLOAT64;
      auto const source = logical_type::make(sizeof(Float) == 4 ? type_id::FLOAT : type_id::DOUBLE);
      auto col = make_bulk_column<Float>(cudf::data_type{source_id}, values, {}, stream, mr);
      cudf::table_view const tv{{col->view()}};
      auto const out =
        evaluate(*make_cast(make_ref_typed(0, source), hugeint_t, /*try_cast=*/true), tv);
      REQUIRE(out->view().column(0).type() == hugeint_column);
      auto const valids = copy_valids_to_host(out->view().column(0));
      auto const result = copy_column_to_host<__int128_t>(out->view().column(0));
      for (std::size_t row = 0; row < values.size(); ++row) {
        CAPTURE(row, values[row]);
        auto const expected = duckdb_oracle::float_to_hugeint(values[row]);
        CHECK(valids[row] == expected.has_value());
        if (valids[row] && expected) { CHECK(result[row] == *expected); }
      }
    };
    // DuckDB: 0, 2, 2, 3, 4, -2, -3, then values of 39 digits, then NULL from 2^127 and below
    // -2^127.
    check(doubles);
    std::vector<float> floats;
    for (double const v : doubles) {
      floats.push_back(static_cast<float>(v));
    }
    floats.push_back(std::nextafter(std::ldexp(1.0F, 127), 0.0F));
    check(floats);
  }

  SECTION("HUGEINT to DOUBLE and FLOAT converts the integer")
  {
    __int128_t const two_pow_126 = __int128_t{1} << 126;
    std::vector<__int128_t> const values{
      0, 5, -two_pow_126, (two_pow_126 - 1) * 2 + 1, (__int128_t{1} << 100) + 1};
    auto col = make_bulk_column<__int128_t>(hugeint_column, values, {}, stream, mr);
    cudf::table_view const tv{{col->view()}};
    auto const cast_to = [&](type_id target) {
      return evaluate(
        *make_cast(make_ref_typed(0, hugeint_t), logical_type::make(target), /*try_cast=*/true),
        tv);
    };
    CHECK(copy_column_to_host<double>(cast_to(type_id::DOUBLE)->view().column(0)) ==
          std::vector<double>{
            0.0, 5.0, -std::ldexp(1.0, 126), std::ldexp(1.0, 127), std::ldexp(1.0, 100)});
    CHECK(copy_column_to_host<float>(cast_to(type_id::FLOAT)->view().column(0)) ==
          std::vector<float>{
            0.0F, 5.0F, -std::ldexp(1.0F, 126), std::ldexp(1.0F, 127), std::ldexp(1.0F, 100)});
  }
}

TEST_CASE("nvrtc_jit - a timestamp cast to seconds or milliseconds fails where DuckDB's does",
          "[expression_evaluator][nvrtc_jit][cast][timestamp_bounds][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const nvrtc  = nvrtc_policy;
  auto const ts_max = std::numeric_limits<std::int64_t>::max();
  auto const ts_min = std::numeric_limits<std::int64_t>::min();
  // The last microseconds of DuckDB's timestamp range (294247-01-10 04:00:54.775806 is the last
  // one), the first ones, both infinities, and ordinary ties on both sides of the epoch.
  std::vector<std::int64_t> const ticks{ts_max - 1,
                                        ts_max - 1 - 307,
                                        ts_max - 1 - 306,
                                        9223372036854500000,
                                        9223372036854499999,
                                        ts_min,
                                        ts_min + 1,
                                        ts_min + 2,
                                        ts_min + 808,
                                        ts_min + 809,
                                        -9223372036854500000,
                                        -9223372036854500001,
                                        ts_max,
                                        -ts_max,
                                        1500,
                                        -1500,
                                        500,
                                        -500,
                                        499,
                                        -499,
                                        1'500'000,
                                        -1'500'000,
                                        499'999,
                                        0};
  struct conversion {
    type_id source;
    type_id target;
    std::optional<std::int64_t> (*duckdb)(std::int64_t);
    bool can_fail;
  };
  using duckdb::timestamp_ms_t;
  using duckdb::timestamp_ns_t;
  using duckdb::timestamp_sec_t;
  using duckdb::timestamp_t;
  std::vector<conversion> const conversions{
    {type_id::TIMESTAMP,
     type_id::TIMESTAMP_SEC,
     &duckdb_oracle::timestamp<timestamp_t, timestamp_sec_t>,
     true},
    {type_id::TIMESTAMP,
     type_id::TIMESTAMP_MS,
     &duckdb_oracle::timestamp<timestamp_t, timestamp_ms_t>,
     true},
    {type_id::TIMESTAMP_MS,
     type_id::TIMESTAMP_SEC,
     &duckdb_oracle::timestamp<timestamp_ms_t, timestamp_sec_t>,
     true},
    {type_id::TIMESTAMP_NS,
     type_id::TIMESTAMP_MS,
     &duckdb_oracle::timestamp<timestamp_ns_t, timestamp_ms_t>,
     false},
    {type_id::TIMESTAMP_NS,
     type_id::TIMESTAMP,
     &duckdb_oracle::timestamp<timestamp_ns_t, timestamp_t>,
     false}};

  for (std::size_t index = 0; index < conversions.size(); ++index) {
    auto const& [source, target, duckdb_cast, can_fail] = conversions[index];
    CAPTURE(index);
    auto col = make_bulk_column<std::int64_t>(
      sirius::require_cudf_type(logical_type::make(source)), ticks, {}, stream, mr);
    cudf::table_view const tv{{col->view()}};
    auto const cast = [&](bool try_cast) {
      return make_cast(
        make_ref_typed(0, logical_type::make(source)), logical_type::make(target), try_cast);
    };

    // TRY_CAST is NULL exactly where DuckDB's cast fails.
    auto const try_expr = cast(true);
    exp_executor try_exec(*try_expr, mr, stream, nvrtc);
    auto const out    = try_exec.evaluate(tv);
    auto const valids = copy_valids_to_host(out->view().column(0));
    auto const values = copy_column_to_host<std::int64_t>(out->view().column(0));
    bool any_failure  = false;
    for (std::size_t row = 0; row < ticks.size(); ++row) {
      CAPTURE(row, ticks[row]);
      auto const expected = duckdb_cast(ticks[row]);
      any_failure         = any_failure || !expected.has_value();
      CHECK(valids[row] == expected.has_value());
      if (valids[row] && expected) { CHECK(values[row] == *expected); }
    }
    CHECK(any_failure == can_fail);

    // CAST raises where a row fails.
    auto const strict_expr = cast(false);
    exp_executor strict_exec(*strict_expr, mr, stream, nvrtc);
    if (any_failure) {
      REQUIRE_THROWS_AS(strict_exec.evaluate(tv), sirius::invalid_input_exception);
    } else {
      auto const strict_out = strict_exec.evaluate(tv);
      CHECK(copy_column_to_host<std::int64_t>(strict_out->view().column(0)) == values);
    }
  }
}

TEST_CASE("Public numeric casts agree across every execution strategy",
          "[expression_evaluator][cast][public_numeric_casts]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream      = cudf::get_default_stream();
  auto mr          = get_resource_ref(*space);
  auto public_cast = [](sirius_data_type from, sirius_data_type to, bool try_cast = false) {
    namespace plan = sirius::c_api::plan;
    const sirius_field field{"value", 5, from, 1};
    sirius_schema* schema_raw = nullptr;
    REQUIRE(sirius_schema_create(&field, 1, &schema_raw, nullptr) == SIRIUS_SUCCESS);
    const plan::owner<sirius_schema> schema(schema_raw);
    sirius_plan_node* node_raw = nullptr;
    REQUIRE(sirius_plan_scan_parquet("unused.parquet", 14, schema.get(), &node_raw, nullptr) ==
            SIRIUS_SUCCESS);
    const plan::owner<sirius_plan_node> input(node_raw);
    sirius_expression* raw = nullptr;
    REQUIRE(sirius_expression_column(input.get(), 0, &raw, nullptr) == SIRIUS_SUCCESS);
    const plan::owner<sirius_expression> column(raw);
    REQUIRE(sirius_expression_cast(column.get(), to, &raw, nullptr) == SIRIUS_SUCCESS);
    const plan::owner<sirius_expression> converted(raw);
    auto result = sirius::planner::lower_prepared_expression(*converted);
    // TRY_CAST is an engine operation; the public cast constructor remains strict.
    result->get<sirius::ast::cast>().try_cast = try_cast;
    return result;
  };
  const auto strategy =
    GENERATE(Catch::Generators::from_range(sirius::all_expression_evaluator_strategies));
  {
    CAPTURE(sirius::strategy_to_string(strategy));
    const sirius::expression_query_policy policy{strategy};

    SECTION("Int64 narrowing checks both limits and preserves NULL")
    {
      const auto low  = int64_t{std::numeric_limits<int32_t>::min()};
      const auto high = int64_t{std::numeric_limits<int32_t>::max()};
      auto input      = make_bulk_column<int64_t>(cudf::data_type{cudf::type_id::INT64},
                                                  {low, high, low - 1, high + 1, 0, 0},
                                                  {true, true, true, true, true, false},
                                             stream,
                                             mr);
      cudf::table_view table{{input->view()}};
      auto cast = public_cast(SIRIUS_TYPE_INT64, SIRIUS_TYPE_INT32, true);
      exp_executor exec(*cast, mr, stream, policy);
      auto out = exec.evaluate(table);
      CHECK(copy_valids_to_host(out->view().column(0)) ==
            std::vector<bool>{true, true, false, false, true, false});
      auto values = copy_column_to_host<int32_t>(out->view().column(0));
      CHECK(values[0] == low);
      CHECK(values[1] == high);
      cast->get<sirius::ast::cast>().try_cast = false;
      exp_executor strict(*cast, mr, stream, policy);
      CHECK_THROWS_AS(strict.evaluate(table), sirius::invalid_input_exception);
    }

    SECTION("Float32 to integers rounds ties to even and rejects nonfinite values")
    {
      auto input = make_bulk_column<float>(cudf::data_type{cudf::type_id::FLOAT32},
                                           {2.5f,
                                            -2.5f,
                                            3.5f,
                                            -3.5f,
                                            std::numeric_limits<float>::quiet_NaN(),
                                            std::numeric_limits<float>::infinity(),
                                            0.0f,
                                            0.0f},
                                           {true, true, true, true, true, true, true, false},
                                           stream,
                                           mr);
      cudf::table_view table{{input->view()}};
      for (auto target : {SIRIUS_TYPE_INT32, SIRIUS_TYPE_INT64}) {
        auto cast = public_cast(SIRIUS_TYPE_FLOAT32, target, true);
        exp_executor exec(*cast, mr, stream, policy);
        auto out = exec.evaluate(table);
        CHECK(copy_valids_to_host(out->view().column(0)) ==
              std::vector<bool>{true, true, true, true, false, false, true, false});
        if (target == SIRIUS_TYPE_INT32) {
          auto values = copy_column_to_host<int32_t>(out->view().column(0));
          CHECK(std::vector<int32_t>(values.begin(), values.begin() + 4) ==
                std::vector<int32_t>{2, -2, 4, -4});
        } else {
          auto values = copy_column_to_host<int64_t>(out->view().column(0));
          CHECK(std::vector<int64_t>(values.begin(), values.begin() + 4) ==
                std::vector<int64_t>{2, -2, 4, -4});
        }
      }
    }

    SECTION("Float32 integer conversions check the representable values around each limit")
    {
      for (auto target : {SIRIUS_TYPE_INT32, SIRIUS_TYPE_INT64}) {
        const float end = std::ldexp(1.0f, target == SIRIUS_TYPE_INT32 ? 31 : 63);
        auto input =
          make_bulk_column<float>(cudf::data_type{cudf::type_id::FLOAT32},
                                  {end,
                                   std::nextafter(end, 0.0f),
                                   -end,
                                   std::nextafter(-end, -std::numeric_limits<float>::infinity())},
                                  {},
                                  stream,
                                  mr);
        cudf::table_view table{{input->view()}};
        auto cast = public_cast(SIRIUS_TYPE_FLOAT32, target, true);
        exp_executor exec(*cast, mr, stream, policy);
        auto out = exec.evaluate(table);
        CHECK(copy_valids_to_host(out->view().column(0)) ==
              std::vector<bool>{false, true, true, false});
        if (target == SIRIUS_TYPE_INT32) {
          CHECK(copy_column_to_host<int32_t>(out->view().column(0))[2] ==
                std::numeric_limits<int32_t>::min());
        } else {
          CHECK(copy_column_to_host<int64_t>(out->view().column(0))[2] ==
                std::numeric_limits<int64_t>::min());
        }
        cast->get<sirius::ast::cast>().try_cast = false;
        exp_executor strict(*cast, mr, stream, policy);
        CHECK_THROWS_AS(strict.evaluate(table), sirius::invalid_input_exception);
      }
    }

    SECTION("Float64 to Float32 allows rounding and nonfinite inputs but checks overflow")
    {
      const double maximum  = std::numeric_limits<float>::max();
      const double tiny     = std::numeric_limits<float>::denorm_min();
      const double infinity = std::numeric_limits<double>::infinity();
      auto input            = make_bulk_column<double>(
        cudf::data_type{cudf::type_id::FLOAT64},
        {0.0,
                    -0.0,
                    0.1,
                    maximum,
                    maximum * 2,
                    -maximum * 2,
                    infinity,
                    -infinity,
                    std::numeric_limits<double>::quiet_NaN(),
                    tiny,
                    tiny / 2,
                    -tiny / 2,
                    1.0 + std::ldexp(1.0, -24),
                    std::nextafter(maximum, infinity),
                    0.0},
        {true, true, true, true, true, true, true, true, true, true, true, true, true, true, false},
        stream,
        mr);
      cudf::table_view table{{input->view()}};
      auto cast = public_cast(SIRIUS_TYPE_FLOAT64, SIRIUS_TYPE_FLOAT32, true);
      exp_executor exec(*cast, mr, stream, policy);
      auto out = exec.evaluate(table);
      CHECK(copy_valids_to_host(out->view().column(0)) == std::vector<bool>{true,
                                                                            true,
                                                                            true,
                                                                            true,
                                                                            false,
                                                                            false,
                                                                            true,
                                                                            true,
                                                                            true,
                                                                            true,
                                                                            true,
                                                                            true,
                                                                            true,
                                                                            true,
                                                                            false});
      auto values = copy_column_to_host<float>(out->view().column(0));
      CHECK(values[2] == 0.1f);
      CHECK(values[3] == std::numeric_limits<float>::max());
      CHECK(values[6] == std::numeric_limits<float>::infinity());
      CHECK(values[7] == -std::numeric_limits<float>::infinity());
      CHECK(std::isnan(values[8]));
      CHECK(values[9] == std::numeric_limits<float>::denorm_min());
      CHECK(std::bit_cast<uint32_t>(values[1]) == std::bit_cast<uint32_t>(-0.0f));
      CHECK(std::bit_cast<uint32_t>(values[10]) == std::bit_cast<uint32_t>(0.0f));
      CHECK(std::bit_cast<uint32_t>(values[11]) == std::bit_cast<uint32_t>(-0.0f));
      CHECK(values[12] == 1.0f);
      CHECK(values[13] == std::numeric_limits<float>::max());
      cast->get<sirius::ast::cast>().try_cast = false;
      exp_executor strict(*cast, mr, stream, policy);
      CHECK_THROWS_AS(strict.evaluate(table), sirius::invalid_input_exception);
    }

    SECTION("Numeric to Boolean compares directly to zero before any rounding")
    {
      auto check = [&](auto const& values, cudf::data_type carrier, sirius_data_type type) {
        using T = typename std::decay_t<decltype(values)>::value_type;
        std::vector<bool> valid(values.size(), true);
        valid.back() = false;
        auto input   = make_bulk_column<T>(carrier, values, valid, stream, mr);
        cudf::table_view table{{input->view()}};
        auto cast = public_cast(type, SIRIUS_TYPE_BOOLEAN);
        exp_executor exec(*cast, mr, stream, policy);
        auto out = exec.evaluate(table);
        CHECK(copy_valids_to_host(out->view().column(0)) == valid);
        auto actual = copy_bool_column_to_host(out->view().column(0));
        for (size_t i = 0; i + 1 < values.size(); ++i)
          CHECK(actual[i] == (values[i] != T{0}));
      };
      check(std::vector<double>{0.0,
                                -0.0,
                                0.1,
                                -0.1,
                                std::numeric_limits<double>::quiet_NaN(),
                                std::numeric_limits<double>::infinity(),
                                0.0},
            cudf::data_type{cudf::type_id::FLOAT64},
            SIRIUS_TYPE_FLOAT64);
      check(std::vector<float>{0.0f,
                               -0.0f,
                               0.1f,
                               -0.1f,
                               std::numeric_limits<float>::quiet_NaN(),
                               std::numeric_limits<float>::infinity(),
                               0.0f},
            cudf::data_type{cudf::type_id::FLOAT32},
            SIRIUS_TYPE_FLOAT32);
      check(std::vector<int32_t>{0, -1, 1, std::numeric_limits<int32_t>::min(), 0},
            cudf::data_type{cudf::type_id::INT32},
            SIRIUS_TYPE_INT32);
      check(std::vector<int64_t>{0, -1, 1, std::numeric_limits<int64_t>::max(), 0},
            cudf::data_type{cudf::type_id::INT64},
            SIRIUS_TYPE_INT64);
    }

    SECTION("Boolean to every numeric type is exact and preserves NULL")
    {
      auto input = make_bulk_column<int8_t>(
        cudf::data_type{cudf::type_id::BOOL8}, {0, 1, 0}, {true, true, false}, stream, mr);
      for (auto target :
           {SIRIUS_TYPE_INT32, SIRIUS_TYPE_INT64, SIRIUS_TYPE_FLOAT32, SIRIUS_TYPE_FLOAT64}) {
        auto cast = public_cast(SIRIUS_TYPE_BOOLEAN, target);
        exp_executor exec(*cast, mr, stream, policy);
        auto out          = exec.evaluate(cudf::table_view{{input->view()}});
        const auto column = out->view().column(0);
        CHECK(copy_valids_to_host(column) == std::vector<bool>{true, true, false});
        switch (target) {
          case SIRIUS_TYPE_INT32: {
            auto values = copy_column_to_host<int32_t>(column);
            CHECK(values[0] == 0);
            CHECK(values[1] == 1);
            break;
          }
          case SIRIUS_TYPE_INT64: {
            auto values = copy_column_to_host<int64_t>(column);
            CHECK(values[0] == 0);
            CHECK(values[1] == 1);
            break;
          }
          case SIRIUS_TYPE_FLOAT32: {
            auto values = copy_column_to_host<float>(column);
            CHECK(values[0] == 0.0f);
            CHECK(values[1] == 1.0f);
            break;
          }
          case SIRIUS_TYPE_FLOAT64: {
            auto values = copy_column_to_host<double>(column);
            CHECK(values[0] == 0.0);
            CHECK(values[1] == 1.0);
            break;
          }
        }
      }
    }

    SECTION("Float32 widening is exact for subnormals and preserves special values")
    {
      auto input = make_bulk_column<float>(cudf::data_type{cudf::type_id::FLOAT32},
                                           {0.1f,
                                            -0.0f,
                                            std::numeric_limits<float>::denorm_min(),
                                            std::numeric_limits<float>::max(),
                                            std::numeric_limits<float>::infinity(),
                                            std::numeric_limits<float>::quiet_NaN()},
                                           {},
                                           stream,
                                           mr);
      auto cast  = public_cast(SIRIUS_TYPE_FLOAT32, SIRIUS_TYPE_FLOAT64);
      exp_executor exec(*cast, mr, stream, policy);
      auto out    = exec.evaluate(cudf::table_view{{input->view()}});
      auto values = copy_column_to_host<double>(out->view().column(0));
      CHECK(values[0] == static_cast<double>(0.1f));
      CHECK(std::signbit(values[1]));
      CHECK(values[2] == static_cast<double>(std::numeric_limits<float>::denorm_min()));
      CHECK(values[3] == static_cast<double>(std::numeric_limits<float>::max()));
      CHECK(values[4] == std::numeric_limits<double>::infinity());
      CHECK(std::isnan(values[5]));
    }

    SECTION("Integer to Float32 loses precision only by normal rounding")
    {
      auto input = make_bulk_column<int64_t>(
        cudf::data_type{cudf::type_id::INT64},
        {16777216, 16777217, 16777219, -16777217, std::numeric_limits<int64_t>::max()},
        {},
        stream,
        mr);
      auto cast = public_cast(SIRIUS_TYPE_INT64, SIRIUS_TYPE_FLOAT32);
      exp_executor exec(*cast, mr, stream, policy);
      auto out = exec.evaluate(cudf::table_view{{input->view()}});
      CHECK(copy_column_to_host<float>(out->view().column(0)) ==
            std::vector<float>{16777216.0f, 16777216.0f, 16777220.0f, -16777216.0f, 0x1p63f});
    }
  }
}
