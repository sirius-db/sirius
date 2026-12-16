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
 * @file test_nvrtc_temporal.cpp
 * @brief `NVRTC_JIT` date and timestamp part extraction and date_trunc.
 */

// test
#include "ast_test_support.hpp"

#include <catch.hpp>
#include <utils/cudf_column_builders.hpp>
#include <utils/expression_evaluator_test_utils.hpp>

// sirius
#include <expression/ast/case_expr.hpp>
#include <expression/ast/comparison.hpp>
#include <expression/ast/node.hpp>
#include <expression/function_id.hpp>
#include <expression_evaluator/expression_evaluator.hpp>
#include <helper/logical_type.hpp>
#include <sirius/exception.hpp>

// standard library
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace sirius::expr_test;
using sirius::logical_type;
using sirius::type_id;
using sirius::test::make_bulk_column;

TEST_CASE("nvrtc_jit - temporal extraction and date_trunc match MATERIALIZE and fuse in one kernel",
          "[expression_evaluator][nvrtc_jit][ticket9]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const date_t   = logical_type::make(type_id::DATE);
  auto const ts_s_t   = logical_type::make(type_id::TIMESTAMP_SEC);
  auto const ts_ms_t  = logical_type::make(type_id::TIMESTAMP_MS);
  auto const ts_us_t  = logical_type::make(type_id::TIMESTAMP);
  auto const ts_ns_t  = logical_type::make(type_id::TIMESTAMP_NS);
  auto const bigint_t = logical_type::make(type_id::BIGINT);
  auto const int_t    = logical_type::make(type_id::INTEGER);
  auto const bool_t   = logical_type::make(type_id::BOOLEAN);

  auto const date_inf = std::numeric_limits<std::int32_t>::max();
  auto const date_min = std::numeric_limits<std::int32_t>::lowest();
  auto const ts_inf   = std::numeric_limits<std::int64_t>::max();
  auto const ts_min   = std::numeric_limits<std::int64_t>::lowest();

  SECTION("the earliest timestamp has a date, but truncating to midnight underflows")
  {
    std::vector<std::int64_t> const ticks{ts_min + 2};
    auto const input_col = make_bulk_column(
      cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, ticks, {}, stream, mr);
    cudf::table_view const input{{input_col->view()}};

    auto const cast = make_cast(make_ref_typed(0, ts_us_t), date_t, false);
    exp_executor cast_exec(*cast, mr, stream, nvrtc_policy);
    auto const dates = cast_exec.evaluate(input);
    CHECK(copy_column_to_host<std::int32_t>(dates->view().column(0)) ==
          std::vector<std::int32_t>{-106751992});

    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_str_const("day"));
    args.push_back(make_ref_typed(0, ts_us_t));
    auto const trunc = make_func(sirius::function_id::date_trunc, std::move(args), ts_us_t);
    exp_executor trunc_exec(*trunc, mr, stream, nvrtc_policy);
    CHECK_THROWS_AS(trunc_exec.evaluate(input), sirius::invalid_input_exception);
  }

  SECTION("datetime extraction (year..microsecond) across DATE and all TIMESTAMP precisions")
  {
    // DATE test values:
    // -25509: 1900-02-28 (non-leap century year)
    // -1:     1969-12-31
    // 0:      1970-01-01
    // 11016:  2000-02-29 (leap century year)
    // 19782:  2024-02-29 (leap year)
    // -365:   1969-01-01
    // plus NULL, +/-infinity, and narrowed INT16 DATE carrier
    std::vector<std::int32_t> date_vals = {
      -25509, -365, -1, 0, 11016, 19782, -date_inf, date_inf, 100, 42};
    std::vector<bool> valids = {true, true, true, true, true, true, true, true, false, true};

    // Sub-day timestamps (10 rows matching valids):
    // Row 0: pre-epoch exact day boundary (-25509 * 86400s = 1900-02-28 00:00:00)
    // Row 1: pre-epoch mid-day (-1 tick before epoch: 1969-12-31 23:59:59...)
    // Row 2: pre-epoch with subseconds (-86400 - 3723.040523s = 1969-12-30 22:57:56.959477)
    // Row 3: epoch (0 = 1970-01-01 00:00:00)
    // Row 4: leap day 2000-02-29 12:34:56.789123456
    // Row 5: leap day 2024-02-29 23:59:59.999999999
    // Row 6: ts_min (minimum finite int64)
    // Row 7: ts_inf (+infinity)
    // Row 8: NULL (-ts_inf payload)
    // Row 9: the other infinity for the s/ms columns, whose day count wraps the 32-bit day
    //        count and leaves the time since midnight negative
    std::vector<std::int64_t> ts_s_vals  = {-25509LL * 86400LL,
                                            -1LL,
                                            -86400LL - 3723LL,
                                            0LL,
                                            11016LL * 86400LL + 45296LL,
                                            19782LL * 86400LL + 86399LL,
                                            -2000LL * 365LL * 86400LL - 12345LL,
                                            ts_inf,
                                            -ts_inf,
                                            -ts_inf};
    std::vector<std::int64_t> ts_ms_vals = {-25509LL * 86400'000LL,
                                            -1LL,
                                            -86400'000LL - 3723'040LL,
                                            0LL,
                                            11016LL * 86400'000LL + 45296'789LL,
                                            19782LL * 86400'000LL + 86399'999LL,
                                            -2000LL * 365LL * 86400'000LL - 12345'678LL,
                                            -ts_inf,
                                            ts_inf,
                                            ts_inf};
    std::vector<std::int64_t> ts_us_vals = {-25509LL * 86400'000'000LL,
                                            -1LL,
                                            -86400'000'000LL - 3723'040'523LL,
                                            0LL,
                                            11016LL * 86400'000'000LL + 45296'789'123LL,
                                            19782LL * 86400'000'000LL + 86399'999'999LL,
                                            -2000LL * 365LL * 86400'000'000LL - 12345'678'901LL,
                                            ts_inf,
                                            0LL,
                                            86400'000'000LL + 1LL};
    std::vector<std::int64_t> ts_ns_vals = {-25509LL * 86400'000'000'000LL,
                                            -1LL,
                                            -86400'000'000'000LL - 3723'040'523'789LL,
                                            0LL,
                                            11016LL * 86400'000'000'000LL + 45296'789'123'456LL,
                                            19782LL * 86400'000'000'000LL + 86399'999'999'999LL,
                                            ts_min,
                                            -ts_inf,
                                            0LL,
                                            -1LL};

    // Narrowed INT16 DATE carrier (column 5)
    std::vector<std::int16_t> narrow_date_vals = {
      -25509, -365, -1, 0, 11016, 19782, 1000, -1000, 0, 7};
    auto col_narrow_date = make_bulk_column<std::int16_t>(
      cudf::data_type{cudf::type_id::INT16}, narrow_date_vals, {}, stream, mr);

    auto col_d = make_bulk_column(
      cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, date_vals, valids, stream, mr);
    auto col_s = make_bulk_column(
      cudf::data_type{cudf::type_id::TIMESTAMP_SECONDS}, ts_s_vals, valids, stream, mr);
    auto col_ms = make_bulk_column(
      cudf::data_type{cudf::type_id::TIMESTAMP_MILLISECONDS}, ts_ms_vals, valids, stream, mr);
    auto col_us = make_bulk_column(
      cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, ts_us_vals, valids, stream, mr);
    auto col_ns = make_bulk_column(
      cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS}, ts_ns_vals, valids, stream, mr);

    cudf::table_view tv{{col_d->view(),
                         col_s->view(),
                         col_ms->view(),
                         col_us->view(),
                         col_ns->view(),
                         col_narrow_date->view()}};

    std::vector<sirius::function_id> const extract_fids = {sirius::function_id::year,
                                                           sirius::function_id::month,
                                                           sirius::function_id::day,
                                                           sirius::function_id::hour,
                                                           sirius::function_id::minute,
                                                           sirius::function_id::second,
                                                           sirius::function_id::millisecond,
                                                           sirius::function_id::microsecond};

    std::vector<std::pair<std::uint32_t, logical_type>> const col_specs = {
      {0, date_t}, {1, ts_s_t}, {2, ts_ms_t}, {3, ts_us_t}, {4, ts_ns_t}, {5, date_t}};

    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    for (auto const& [col_idx, ltype] : col_specs) {
      for (auto const fid : extract_fids) {
        std::vector<std::unique_ptr<ast_node>> args;
        args.push_back(make_ref_typed(col_idx, ltype));
        exprs.push_back(make_func(fid, std::move(args), bigint_t));
      }
    }

    exp_executor mat_exec(exprs, mr, stream, materialize_policy);
    exp_executor jit_exec(exprs, mr, stream, nvrtc_policy);

    auto mat_out = mat_exec.evaluate(tv);
    auto jit_out = jit_exec.evaluate(tv);
    REQUIRE(mat_out != nullptr);
    REQUIRE(jit_out != nullptr);
    CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);
    expect_tables_equal(jit_out->view(), mat_out->view());
  }

  SECTION("date_trunc across all supported units and temporal types matches MATERIALIZE")
  {
    std::vector<std::int32_t> date_vals = {-25509, -1, 0, 11016, 19782, 42};
    std::vector<bool> valids            = {true, true, true, true, true, false};
    std::vector<std::int64_t> ts_s_vals = {
      -86400LL - 3723LL, -1LL, 0LL, 11016LL * 86400LL + 45296LL, 86400LL, 0LL};
    std::vector<std::int64_t> ts_ms_vals = {
      -86400'000LL - 3723'040LL, -1LL, 0LL, 11016LL * 86400'000LL + 45296'789LL, 1234LL, 0LL};
    std::vector<std::int64_t> ts_us_vals = {-86400'000'000LL - 3723'040'523LL,
                                            -1LL,
                                            0LL,
                                            11016LL * 86400'000'000LL + 45296'789'123LL,
                                            -365LL * 86400'000'000LL - 1LL,
                                            0LL};
    std::vector<std::int64_t> ts_ns_vals = {-86400'000'000'000LL - 3723'040'523'789LL,
                                            -1LL,
                                            0LL,
                                            11016LL * 86400'000'000'000LL + 45296'789'123'456LL,
                                            -365LL * 86400'000'000'000LL - 1LL,
                                            0LL};

    auto col_d = make_bulk_column(
      cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, date_vals, valids, stream, mr);
    auto col_s = make_bulk_column(
      cudf::data_type{cudf::type_id::TIMESTAMP_SECONDS}, ts_s_vals, valids, stream, mr);
    auto col_ms = make_bulk_column(
      cudf::data_type{cudf::type_id::TIMESTAMP_MILLISECONDS}, ts_ms_vals, valids, stream, mr);
    auto col_us = make_bulk_column(
      cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, ts_us_vals, valids, stream, mr);
    auto col_ns = make_bulk_column(
      cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS}, ts_ns_vals, valids, stream, mr);

    cudf::table_view tv{
      {col_d->view(), col_s->view(), col_ms->view(), col_us->view(), col_ns->view()}};

    std::vector<std::string> const units = {
      "day", "hour", "minute", "second", "millisecond", "microsecond"};
    // date_trunc on a DATE returns TIMESTAMP, which the loop after this one covers.
    std::vector<std::pair<std::uint32_t, logical_type>> const col_specs = {
      {1, ts_s_t}, {2, ts_ms_t}, {3, ts_us_t}, {4, ts_ns_t}};

    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    for (auto const& [col_idx, ltype] : col_specs) {
      for (auto const& unit : units) {
        std::vector<std::unique_ptr<ast_node>> args;
        args.push_back(make_str_const(unit));
        args.push_back(make_ref_typed(col_idx, ltype));
        exprs.push_back(make_func(sirius::function_id::date_trunc, std::move(args), ltype));
      }
    }
    // Also test DuckDB's DATE -> TIMESTAMP return type on date_trunc('day', date_col)
    for (auto const& unit : units) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_str_const(unit));
      args.push_back(make_ref_typed(0, date_t));
      exprs.push_back(make_func(sirius::function_id::date_trunc, std::move(args), ts_us_t));
    }

    exp_executor mat_exec(exprs, mr, stream, materialize_policy);
    exp_executor jit_exec(exprs, mr, stream, nvrtc_policy);

    auto mat_out = mat_exec.evaluate(tv);
    auto jit_out = jit_exec.evaluate(tv);
    REQUIRE(mat_out != nullptr);
    REQUIRE(jit_out != nullptr);
    expect_tables_equal(jit_out->view(), mat_out->view());
  }

  SECTION("date_trunc returns an infinite DATE or timestamp as the infinity of its result type")
  {
    auto const date_inf                       = std::numeric_limits<std::int32_t>::max();
    std::vector<std::int32_t> const date_vals = {date_inf, -date_inf};
    std::vector<std::int64_t> const ts_vals   = {ts_inf, -ts_inf};
    auto col_d =
      make_bulk_column(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, date_vals, {}, stream, mr);
    auto col_s =
      make_bulk_column(cudf::data_type{cudf::type_id::TIMESTAMP_SECONDS}, ts_vals, {}, stream, mr);
    auto col_ms = make_bulk_column(
      cudf::data_type{cudf::type_id::TIMESTAMP_MILLISECONDS}, ts_vals, {}, stream, mr);
    auto col_us = make_bulk_column(
      cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, ts_vals, {}, stream, mr);
    auto col_ns = make_bulk_column(
      cudf::data_type{cudf::type_id::TIMESTAMP_NANOSECONDS}, ts_vals, {}, stream, mr);
    cudf::table_view tv{
      {col_d->view(), col_s->view(), col_ms->view(), col_us->view(), col_ns->view()}};

    // Expected values are explicit: MATERIALIZE truncates an infinite timestamp like any other
    // value. The result type is the source's or, as DuckDB returns, TIMESTAMP.
    std::vector<std::tuple<std::uint32_t, logical_type, logical_type>> const col_specs = {
      {0, date_t, ts_us_t},
      {1, ts_s_t, ts_s_t},
      {1, ts_s_t, ts_us_t},
      {2, ts_ms_t, ts_ms_t},
      {2, ts_ms_t, ts_us_t},
      {3, ts_us_t, ts_us_t},
      {4, ts_ns_t, ts_ns_t},
      {4, ts_ns_t, ts_us_t}};
    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    for (auto const& [col_idx, source, result] : col_specs) {
      for (auto const* unit : {"day", "hour", "second", "microsecond"}) {
        std::vector<std::unique_ptr<ast_node>> args;
        args.push_back(make_str_const(unit));
        args.push_back(make_ref_typed(col_idx, source));
        exprs.push_back(make_func(sirius::function_id::date_trunc, std::move(args), result));
      }
    }

    exp_executor jit_exec(exprs, mr, stream, nvrtc_policy);
    auto const out = jit_exec.evaluate(tv);
    REQUIRE(out != nullptr);
    for (cudf::size_type c = 0; c < out->num_columns(); ++c) {
      CAPTURE(c);
      CHECK(out->view().column(c).null_count() == 0);
      CHECK(copy_column_to_host<std::int64_t>(out->view().column(c)) == ts_vals);
    }
  }

  SECTION(
    "compound expressions combining temporal extraction and date_trunc with arithmetic, "
    "comparisons, and CASE")
  {
    std::vector<std::int64_t> ts_us_vals = {
      -86400'000'000LL - 3723'040'523LL,            // 1969-12-30 22:57:56.959477
      0LL,                                          // 1970-01-01 00:00:00.000000
      11016LL * 86400'000'000LL + 45296'789'123LL,  // 2000-02-29 12:34:56.789123
      19782LL * 86400'000'000LL + 86399'999'999LL,  // 2024-02-29 23:59:59.999999
      -1LL,                                         // 1969-12-31 23:59:59.999999
      0LL};
    std::vector<bool> valids = {true, true, true, true, true, false};
    auto col_us              = make_bulk_column(
      cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS}, ts_us_vals, valids, stream, mr);
    cudf::table_view tv{{col_us->view()}};

    auto make_extract = [&](sirius::function_id fid) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, ts_us_t));
      return make_func(fid, std::move(args), bigint_t);
    };
    auto make_trunc = [&](std::string const& unit) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_str_const(unit));
      args.push_back(make_ref_typed(0, ts_us_t));
      return make_func(sirius::function_id::date_trunc, std::move(args), ts_us_t);
    };
    auto make_bin_func = [&](sirius::function_id fid,
                             std::unique_ptr<ast_node> lhs,
                             std::unique_ptr<ast_node> rhs,
                             logical_type ret) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(std::move(lhs));
      args.push_back(std::move(rhs));
      return make_func(fid, std::move(args), ret);
    };

    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    // 1. year(t) * 10000 + month(t) * 100 + day(t)
    auto y_scaled = make_bin_func(sirius::function_id::mul,
                                  make_extract(sirius::function_id::year),
                                  make_bigint_const(10000),
                                  bigint_t);
    auto m_scaled = make_bin_func(sirius::function_id::mul,
                                  make_extract(sirius::function_id::month),
                                  make_bigint_const(100),
                                  bigint_t);
    auto ym =
      make_bin_func(sirius::function_id::add, std::move(y_scaled), std::move(m_scaled), bigint_t);
    exprs.push_back(make_bin_func(
      sirius::function_id::add, std::move(ym), make_extract(sirius::function_id::day), bigint_t));

    // 2. CASE WHEN year(t) >= 2000 THEN millisecond(t) + microsecond(t) ELSE hour(t) * 60 +
    // minute(t) END
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back({make_cmp(sirius::comparison_type::ge,
                              make_extract(sirius::function_id::year),
                              make_bigint_const(2000)),
                     make_bin_func(sirius::function_id::add,
                                   make_extract(sirius::function_id::millisecond),
                                   make_extract(sirius::function_id::microsecond),
                                   bigint_t)});
    auto hm = make_bin_func(sirius::function_id::add,
                            make_bin_func(sirius::function_id::mul,
                                          make_extract(sirius::function_id::hour),
                                          make_bigint_const(60),
                                          bigint_t),
                            make_extract(sirius::function_id::minute),
                            bigint_t);
    exprs.push_back(std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), std::move(hm), bigint_t}));

    // 3. date_trunc('hour', t) == date_trunc('day', t)
    exprs.push_back(
      make_cmp(sirius::comparison_type::equal, make_trunc("hour"), make_trunc("day")));

    // 4. hour(date_trunc('day', t)) + minute(date_trunc('hour', t))
    std::vector<std::unique_ptr<ast_node>> h_args;
    h_args.push_back(make_trunc("day"));
    std::vector<std::unique_ptr<ast_node>> min_args;
    min_args.push_back(make_trunc("hour"));
    exprs.push_back(
      make_bin_func(sirius::function_id::add,
                    make_func(sirius::function_id::hour, std::move(h_args), bigint_t),
                    make_func(sirius::function_id::minute, std::move(min_args), bigint_t),
                    bigint_t));

    // Verify NVRTC_JIT compiles and fuses the compound expressions
    std::vector<cudf::column_view> extra_views = {col_us->view()};
    std::vector<std::int16_t> nd_vals          = {-1, 0, 11016, 19782, 100, 0};
    auto narrow_date_col                       = make_bulk_column<std::int16_t>(
      cudf::data_type{cudf::type_id::INT16}, nd_vals, {}, stream, mr);
    cudf::table_view tv_with_narrow{{col_us->view(), narrow_date_col->view()}};
    std::vector<std::unique_ptr<ast_node>> y_narrow_args;
    y_narrow_args.push_back(make_ref_typed(1, date_t));
    exprs.push_back(make_func(sirius::function_id::year, std::move(y_narrow_args), bigint_t));

    exp_executor mat_exec(exprs, mr, stream, materialize_policy);
    exp_executor jit_exec(exprs, mr, stream, nvrtc_policy);

    auto mat_out = mat_exec.evaluate(tv_with_narrow);
    auto jit_out = jit_exec.evaluate(tv_with_narrow);
    REQUIRE(mat_out != nullptr);
    REQUIRE(jit_out != nullptr);
    CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);
    expect_tables_equal(jit_out->view(), mat_out->view());
  }
}
