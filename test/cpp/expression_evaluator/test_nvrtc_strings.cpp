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
 * @file test_nvrtc_strings.cpp
 * @brief `NVRTC_JIT` string comparisons and functions, LIKE, and the Materialization Boundaries of
 * string and struct sub-trees.
 */

// test
#include "ast_test_support.hpp"

#include <catch.hpp>
#include <utils/cudf_column_builders.hpp>
#include <utils/expression_evaluator_test_utils.hpp>

// sirius
#include "codegen/jit/kernel_cache.hpp"

#include <expression/ast/case_expr.hpp>
#include <expression/ast/coalesce.hpp>
#include <expression/ast/comparison.hpp>
#include <expression/ast/conjunction.hpp>
#include <expression/ast/node.hpp>
#include <expression/function_id.hpp>
#include <expression_evaluator/expression_evaluator.hpp>
#include <expression_evaluator/nvrtc/translation_context.hpp>
#include <helper/logical_type.hpp>

// cudf, etc.
#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda_runtime_api.h>

// standard library
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace sirius::expr_test;
using sirius::logical_type;
using sirius::type_id;
using sirius::test::make_bulk_strings;

TEST_CASE(
  "nvrtc_jit - string comparisons, functions, substring, and mixed-length strings match "
  "MATERIALIZE",
  "[expression_evaluator][nvrtc_jit][ticket10]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const varchar_t = logical_type::make(type_id::VARCHAR);
  auto const bigint_t  = logical_type::make(type_id::BIGINT);
  auto const int_t     = logical_type::make(type_id::INTEGER);
  auto const bool_t    = logical_type::make(type_id::BOOLEAN);

  auto make_str_col = [&](std::vector<std::string> const& rows,
                          std::vector<bool> const& valids = {},
                          bool int64_offsets              = false) {
    auto const n = static_cast<cudf::size_type>(rows.size());
    std::string chars;
    std::vector<std::int64_t> offsets(rows.size() + 1, 0);
    for (std::size_t i = 0; i < rows.size(); ++i) {
      if (valids.empty() || valids[i]) { chars += rows[i]; }
      offsets[i + 1] = static_cast<std::int64_t>(chars.size());
    }

    rmm::device_buffer chars_buf(chars.data(), chars.size(), stream, mr);
    std::unique_ptr<cudf::column> offsets_col;
    if (int64_offsets) {
      offsets_col = cudf::make_numeric_column(
        cudf::data_type{cudf::type_id::INT64}, n + 1, cudf::mask_state::UNALLOCATED, stream, mr);
      REQUIRE(cudaMemcpy(offsets_col->mutable_view().data<std::int64_t>(),
                         offsets.data(),
                         offsets.size() * sizeof(std::int64_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);
    } else {
      std::vector<std::int32_t> offsets32(offsets.begin(), offsets.end());
      offsets_col = cudf::make_numeric_column(
        cudf::data_type{cudf::type_id::INT32}, n + 1, cudf::mask_state::UNALLOCATED, stream, mr);
      REQUIRE(cudaMemcpy(offsets_col->mutable_view().data<std::int32_t>(),
                         offsets32.data(),
                         offsets32.size() * sizeof(std::int32_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);
    }

    auto mask_buf = cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr);
    cudf::size_type null_count = 0;
    if (!valids.empty()) {
      mask_buf   = cudf::create_null_mask(n, cudf::mask_state::ALL_VALID, stream, mr);
      auto* mptr = static_cast<cudf::bitmask_type*>(mask_buf.data());
      for (cudf::size_type i = 0; i < n; ++i) {
        if (!valids[i]) {
          cudf::set_null_mask(mptr, i, i + 1, false, stream);
          ++null_count;
        }
      }
    }
    return cudf::make_strings_column(
      n, std::move(offsets_col), std::move(chars_buf), null_count, std::move(mask_buf));
  };

  auto check_tables_match = [&](cudf::table_view jit_tv, cudf::table_view mat_tv) {
    REQUIRE(jit_tv.num_columns() == mat_tv.num_columns());
    REQUIRE(jit_tv.num_rows() == mat_tv.num_rows());
    auto const n_rows = jit_tv.num_rows();
    for (cudf::size_type c = 0; c < jit_tv.num_columns(); ++c) {
      CAPTURE(c);
      auto const jcol = jit_tv.column(c);
      auto const mcol = mat_tv.column(c);
      REQUIRE(jcol.type() == mcol.type());
      CHECK(jcol.null_count() == mcol.null_count());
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
          CAPTURE(r);
          CHECK(std::memcmp(
                  jbytes.data() + r * elem_size, mbytes.data() + r * elem_size, elem_size) == 0);
        }
      }
    }
  };

  SECTION(
    "string comparisons, BETWEEN, IN, strlen, length (UTF-8), PREFIX, SUFFIX, CONTAINS, LIKE, "
    "NOT LIKE, and CASE/COALESCE over nullable, non-nullable, INT64-offset, and sliced columns")
  {
    std::vector<std::string> rows_a = {
      "",
      "13-456-7890",
      "31-999-0000",
      "http://sirius.db/query",
      "https://nvidia.com/cudf",
      "special requests: handle with care",
      "express packages pending delivery",
      "a\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x8A"
      "z",  // 5 UTF-8 chars, 11 bytes (1 + 2 + 3 + 4 + 1)
      "\xC3\xB1"
      "and\xC3\xBA",  // 5 UTF-8 chars, 7 bytes
      "ababa",
      "BUILDING",
      "AUTOMOBILE",
    };
    std::vector<bool> valids_a = {
      true, true, true, true, true, true, true, true, true, true, false, true};

    std::vector<std::string> rows_b = {
      "",
      "13-456-7890",
      "31-000-0000",
      "http://sirius.db/other",
      "https://nvidia.com/cudf",
      "special requests: urgent",
      "regular packages",
      "a\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x8A"
      "z",
      "nand",
      "ababa",
      "BUILDING",
      "MACHINERY",
    };
    std::vector<bool> valids_b = {
      true, true, false, true, true, true, true, true, true, false, false, true};

    auto col_a_nullable = make_str_col(rows_a, valids_a, /*int64_offsets=*/false);
    auto col_b_int64    = make_str_col(rows_b, valids_b, /*int64_offsets=*/true);
    auto col_c_nonnull  = make_str_col(rows_a, {}, /*int64_offsets=*/false);

    // Narrowed INT16 column (to verify zero full-column restoration casts in fused kernel)
    std::vector<std::int16_t> narrow_vals = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    auto col_narrow                       = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT16}, 12, cudf::mask_state::UNALLOCATED, stream, mr);
    REQUIRE(cudaMemcpy(col_narrow->mutable_view().data<std::int16_t>(),
                       narrow_vals.data(),
                       12 * sizeof(std::int16_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    auto build_exprs = [&]() {
      duckdb::vector<std::unique_ptr<ast_node>> exprs;

      // 1. All 8 comparison operators (col vs constant and col vs col)
      for (auto const op : {sirius::comparison_type::equal,
                            sirius::comparison_type::not_equal,
                            sirius::comparison_type::lt,
                            sirius::comparison_type::le,
                            sirius::comparison_type::gt,
                            sirius::comparison_type::ge,
                            sirius::comparison_type::distinct_from,
                            sirius::comparison_type::not_distinct_from}) {
        exprs.push_back(make_cmp(op, make_ref_typed(0, varchar_t), make_str_const("AUTOMOBILE")));
        exprs.push_back(make_cmp(op, make_ref_typed(0, varchar_t), make_ref_typed(1, varchar_t)));
      }

      // 2. BETWEEN (inclusive and exclusive)
      exprs.push_back(make_between(make_ref_typed(0, varchar_t),
                                   make_str_const("13-000"),
                                   make_str_const("http://z"),
                                   true,
                                   true));
      exprs.push_back(make_between(make_ref_typed(2, varchar_t),
                                   make_str_const("13-456-7890"),
                                   make_str_const("ababa"),
                                   false,
                                   false));

      // 3. IN and NOT IN (constant list and column operands)
      {
        std::vector<std::unique_ptr<ast_node>> vals;
        vals.push_back(make_str_const("BUILDING"));
        vals.push_back(make_str_const("AUTOMOBILE"));
        vals.push_back(make_str_const("ababa"));
        exprs.push_back(make_in(make_ref_typed(0, varchar_t), std::move(vals), false));
      }
      {
        std::vector<std::unique_ptr<ast_node>> vals;
        vals.push_back(make_ref_typed(1, varchar_t));
        exprs.push_back(make_in(make_ref_typed(0, varchar_t), std::move(vals), true));
      }

      // 4. strlen and length (UTF-8 character count vs byte count)
      for (std::uint32_t col_idx : {0U, 1U, 2U}) {
        std::vector<std::unique_ptr<ast_node>> s_args;
        s_args.push_back(make_ref_typed(col_idx, varchar_t));
        exprs.push_back(make_func(sirius::function_id::strlen, std::move(s_args), bigint_t));

        std::vector<std::unique_ptr<ast_node>> l_args;
        l_args.push_back(make_ref_typed(col_idx, varchar_t));
        exprs.push_back(make_func(sirius::function_id::length, std::move(l_args), bigint_t));
      }

      // 5. PREFIX, SUFFIX, CONTAINS
      for (std::string const& needle :
           {"", "http", "https://", "cudf", "requests", "z", "\xE2\x82\xAC"}) {
        {
          std::vector<std::unique_ptr<ast_node>> args;
          args.push_back(make_ref_typed(0, varchar_t));
          args.push_back(make_str_const(needle));
          exprs.push_back(make_func(sirius::function_id::prefix, std::move(args), bool_t));
        }
        {
          std::vector<std::unique_ptr<ast_node>> args;
          args.push_back(make_ref_typed(0, varchar_t));
          args.push_back(make_str_const(needle));
          exprs.push_back(make_func(sirius::function_id::suffix, std::move(args), bool_t));
        }
        {
          std::vector<std::unique_ptr<ast_node>> args;
          args.push_back(make_ref_typed(0, varchar_t));
          args.push_back(make_str_const(needle));
          exprs.push_back(make_func(sirius::function_id::contains, std::move(args), bool_t));
        }
      }

      // 6. LIKE and NOT LIKE (exact, prefix%, %suffix, %lit%, %lit1%lit2%, '_' single-char ASCII &
      // UTF-8)
      for (std::string const& pat : {"",
                                     "%",
                                     "%%%",
                                     "AUTOMOBILE",
                                     "http%",
                                     "%cudf",
                                     "%requests%",
                                     "%special%requests%",
                                     "%express%packages%delivery%",
                                     "%aba",
                                     "13-___-7890",
                                     "a___z",
                                     "_and_",
                                     "%_\xF0\x9F\x98\x8A_%"}) {
        {
          std::vector<std::unique_ptr<ast_node>> args;
          args.push_back(make_ref_typed(0, varchar_t));
          args.push_back(make_str_const(pat));
          exprs.push_back(make_func(sirius::function_id::like, std::move(args), bool_t));
        }
        {
          std::vector<std::unique_ptr<ast_node>> args;
          args.push_back(make_ref_typed(2, varchar_t));
          args.push_back(make_str_const(pat));
          exprs.push_back(make_func(sirius::function_id::not_like, std::move(args), bool_t));
        }
      }

      // 7. CASE / COALESCE over strings consumed in registers + narrowed carrier column
      {
        std::vector<std::unique_ptr<ast_node>> coal_args;
        coal_args.push_back(make_ref_typed(0, varchar_t));
        coal_args.push_back(make_ref_typed(1, varchar_t));
        coal_args.push_back(make_str_const("FALLBACK"));
        auto coal =
          std::make_unique<ast_node>(sirius::ast::coalesce{std::move(coal_args), varchar_t});

        std::vector<std::unique_ptr<ast_node>> len_args;
        len_args.push_back(std::move(coal));
        auto coal_len = make_func(sirius::function_id::length, std::move(len_args), bigint_t);

        std::vector<std::unique_ptr<ast_node>> add_args;
        add_args.push_back(std::move(coal_len));
        add_args.push_back(make_ref_typed(3, bigint_t));
        exprs.push_back(make_func(sirius::function_id::add, std::move(add_args), bigint_t));
      }
      {
        std::vector<sirius::ast::case_expr::when_then> cases;
        std::vector<std::unique_ptr<ast_node>> like_args;
        like_args.push_back(make_ref_typed(0, varchar_t));
        like_args.push_back(make_str_const("%http%"));
        cases.push_back({make_func(sirius::function_id::like, std::move(like_args), bool_t),
                         make_ref_typed(0, varchar_t)});
        auto case_str = std::make_unique<ast_node>(
          sirius::ast::case_expr{std::move(cases), make_str_const("non_url"), varchar_t});

        std::vector<std::unique_ptr<ast_node>> pref_args;
        pref_args.push_back(std::move(case_str));
        pref_args.push_back(make_str_const("https"));
        exprs.push_back(make_func(sirius::function_id::prefix, std::move(pref_args), bool_t));
      }

      return exprs;
    };

    // Full table evaluation
    {
      cudf::table_view tv{
        {col_a_nullable->view(), col_b_int64->view(), col_c_nonnull->view(), col_narrow->view()}};
      auto exprs = build_exprs();
      // The SWAR fast path is a per-query setting; enable it so the `%lit%` patterns exercise the
      // multi-literal matcher on both strategies.
      exp_executor mat_exec(exprs,
                            mr,
                            stream,
                            sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE},
                            exp_executor::default_min_ast_size,
                            /*like_swar_fastpath=*/true);
      exp_executor jit_exec(exprs,
                            mr,
                            stream,
                            sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT},
                            exp_executor::default_min_ast_size,
                            /*like_swar_fastpath=*/true);

      auto mat_out = mat_exec.evaluate(tv);
      auto jit_out = jit_exec.evaluate(tv);
      REQUIRE(mat_out != nullptr);
      REQUIRE(jit_out != nullptr);
      CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);
      check_tables_match(jit_out->view(), mat_out->view());
    }

    // Sliced table evaluation (offset = 2, length = 8)
    {
      auto const sliced_a = cudf::slice(col_a_nullable->view(), {2, 10}, stream)[0];
      auto const sliced_b = cudf::slice(col_b_int64->view(), {2, 10}, stream)[0];
      auto const sliced_c = cudf::slice(col_c_nonnull->view(), {2, 10}, stream)[0];
      auto const sliced_n = cudf::slice(col_narrow->view(), {2, 10}, stream)[0];
      cudf::table_view sliced_tv{{sliced_a, sliced_b, sliced_c, sliced_n}};

      auto exprs = build_exprs();
      exp_executor mat_exec(exprs,
                            mr,
                            stream,
                            sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE},
                            exp_executor::default_min_ast_size,
                            /*like_swar_fastpath=*/true);
      exp_executor jit_exec(exprs,
                            mr,
                            stream,
                            sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT},
                            exp_executor::default_min_ast_size,
                            /*like_swar_fastpath=*/true);

      auto mat_out = mat_exec.evaluate(sliced_tv);
      auto jit_out = jit_exec.evaluate(sliced_tv);
      REQUIRE(mat_out != nullptr);
      REQUIRE(jit_out != nullptr);
      CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);
      check_tables_match(jit_out->view(), mat_out->view());
    }
  }

  SECTION("in-kernel substring consumed by downstream IN, comparison, LIKE, strlen, and length")
  {
    std::vector<std::string> phones = {
      "13-456-7890",
      "31-999-0000",
      "23-111-2222",
      "19-888-7777",
      "http://sirius.db/path",
      "https://nvidia.com",
      "a\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x8A"
      "z",
      "short",
      "",
    };
    std::vector<bool> valids = {true, true, false, true, true, true, true, true, true};
    auto col_phone           = make_str_col(phones, valids, false);

    // Narrowed INT16 column to confirm fused single-kernel execution
    std::vector<std::int16_t> narrow_vals = {10, 20, 30, 40, 50, 60, 70, 80, 90};
    auto col_narrow                       = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT16}, 9, cudf::mask_state::UNALLOCATED, stream, mr);
    REQUIRE(cudaMemcpy(col_narrow->mutable_view().data<std::int16_t>(),
                       narrow_vals.data(),
                       9 * sizeof(std::int16_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    cudf::table_view tv{{col_phone->view(), col_narrow->view()}};

    auto make_substr = [&](std::int64_t offset, std::optional<std::int64_t> len = std::nullopt) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, varchar_t));
      args.push_back(make_bigint_const(offset));
      if (len.has_value()) { args.push_back(make_bigint_const(*len)); }
      return make_func(sirius::function_id::substring, std::move(args), varchar_t);
    };

    duckdb::vector<std::unique_ptr<ast_node>> exprs;

    // 1. TPC-H Q22 shape: substring(c_phone, 1, 2) IN ('13', '31', '23')
    {
      std::vector<std::unique_ptr<ast_node>> in_vals;
      in_vals.push_back(make_str_const("13"));
      in_vals.push_back(make_str_const("31"));
      in_vals.push_back(make_str_const("23"));
      exprs.push_back(make_in(make_substr(1, 2), std::move(in_vals), false));
    }

    // 2. substring(s, 1, 4) = 'http'
    exprs.push_back(
      make_cmp(sirius::comparison_type::equal, make_substr(1, 4), make_str_const("http")));

    // 3. UTF-8 character slicing: substring(col, 2, 3), strlen = 9, length = 3
    {
      std::vector<std::unique_ptr<ast_node>> sl_args;
      sl_args.push_back(make_substr(2, 3));
      exprs.push_back(make_func(sirius::function_id::strlen, std::move(sl_args), bigint_t));

      std::vector<std::unique_ptr<ast_node>> ln_args;
      ln_args.push_back(make_substr(2, 3));
      exprs.push_back(make_func(sirius::function_id::length, std::move(ln_args), bigint_t));

      exprs.push_back(make_cmp(sirius::comparison_type::equal,
                               make_substr(2, 3),
                               make_str_const("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x8A")));
    }

    // 4. Two-argument substring(s, 8) and negative offset substring(s, -4, 4)
    {
      std::vector<std::unique_ptr<ast_node>> like_args;
      like_args.push_back(make_substr(8));
      like_args.push_back(make_str_const("%sirius%"));
      exprs.push_back(make_func(sirius::function_id::like, std::move(like_args), bool_t));

      exprs.push_back(
        make_cmp(sirius::comparison_type::equal, make_substr(-4, 4), make_str_const("7890")));
    }

    // 5. Fused with narrowed carrier column
    {
      std::vector<std::unique_ptr<ast_node>> len_args;
      len_args.push_back(make_substr(1, 5));
      auto sub_len = make_func(sirius::function_id::length, std::move(len_args), bigint_t);
      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(std::move(sub_len));
      add_args.push_back(make_ref_typed(1, bigint_t));
      exprs.push_back(make_func(sirius::function_id::add, std::move(add_args), bigint_t));
    }

    exp_executor mat_exec(exprs,
                          mr,
                          stream,
                          sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE},
                          exp_executor::default_min_ast_size,
                          /*like_swar_fastpath=*/true);
    exp_executor jit_exec(exprs,
                          mr,
                          stream,
                          sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT},
                          exp_executor::default_min_ast_size,
                          /*like_swar_fastpath=*/true);

    auto mat_out = mat_exec.evaluate(tv);
    auto jit_out = jit_exec.evaluate(tv);
    REQUIRE(mat_out != nullptr);
    REQUIRE(jit_out != nullptr);
    CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);
    check_tables_match(jit_out->view(), mat_out->view());
  }

  SECTION(
    "short and long strings across block boundaries match MATERIALIZE and reuse cached kernel")
  {
    // Rows 0..255: normal-length strings (~25 bytes each).
    // Rows 256..511: long strings (~100 bytes each), so one block's rows span far more chars
    // than another's and the kernel's string accesses cross block boundaries.
    std::vector<std::string> rows(520);
    std::vector<bool> valids(520, true);
    for (std::size_t i = 0; i < 256; ++i) {
      if (i % 17 == 0) {
        valids[i] = false;
        rows[i]   = "";
      } else if (i % 3 == 0) {
        rows[i] = "hdr_" + std::to_string(i) + "_special_requests_end";
      } else if (i % 3 == 1) {
        rows[i] = "hdr_" + std::to_string(i) + "_express_packages_end";
      } else {
        rows[i] = "hdr_" + std::to_string(i) + "_ordinary_comment_end";
      }
    }
    std::string const long_pad(80, 'x');
    for (std::size_t i = 256; i < rows.size(); ++i) {
      if (i % 19 == 0) {
        valids[i] = false;
        rows[i]   = "";
      } else if (i % 3 == 0) {
        rows[i] = long_pad + "_special_table_" + std::to_string(i) + "_requests_tail";
      } else if (i % 3 == 1) {
        rows[i] = long_pad + "_express_pkg_" + std::to_string(i) + "_packages_tail";
      } else {
        rows[i] = long_pad + "_normal_row_" + std::to_string(i) + "_nothing_tail";
      }
    }

    auto col_str = make_str_col(rows, valids, false);
    cudf::table_view tv{{col_str->view()}};

    auto make_query = [&](std::string const& like_pat, std::string const& contains_needle) {
      duckdb::vector<std::unique_ptr<ast_node>> exprs;
      {
        std::vector<std::unique_ptr<ast_node>> args;
        args.push_back(make_ref_typed(0, varchar_t));
        args.push_back(make_str_const(like_pat));
        exprs.push_back(make_func(sirius::function_id::like, std::move(args), bool_t));
      }
      {
        std::vector<std::unique_ptr<ast_node>> args;
        args.push_back(make_ref_typed(0, varchar_t));
        args.push_back(make_str_const(like_pat));
        exprs.push_back(make_func(sirius::function_id::not_like, std::move(args), bool_t));
      }
      {
        std::vector<std::unique_ptr<ast_node>> args;
        args.push_back(make_ref_typed(0, varchar_t));
        args.push_back(make_str_const(contains_needle));
        exprs.push_back(make_func(sirius::function_id::contains, std::move(args), bool_t));
      }
      return exprs;
    };

    codegen::jit::KernelCache::instance().clear();
    REQUIRE(codegen::jit::KernelCache::instance().size() == 0);

    auto exprs1 = make_query("%special%requests%", "express");
    exp_executor mat1(exprs1,
                      mr,
                      stream,
                      sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE},
                      exp_executor::default_min_ast_size,
                      /*like_swar_fastpath=*/true);
    exp_executor jit1(exprs1,
                      mr,
                      stream,
                      sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT},
                      exp_executor::default_min_ast_size,
                      /*like_swar_fastpath=*/true);

    auto mat_out1 = mat1.evaluate(tv);
    auto jit_out1 = jit1.evaluate(tv);
    CHECK(codegen::jit::KernelCache::instance().size() == 1);
    check_tables_match(jit_out1->view(), mat_out1->view());

    // Changing runtime string constants reuses the compiled kernel without recompiling!
    auto exprs2 = make_query("%express%packages%", "special");
    exp_executor mat2(exprs2,
                      mr,
                      stream,
                      sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE},
                      exp_executor::default_min_ast_size,
                      /*like_swar_fastpath=*/true);
    exp_executor jit2(exprs2,
                      mr,
                      stream,
                      sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT},
                      exp_executor::default_min_ast_size,
                      /*like_swar_fastpath=*/true);

    auto mat_out2 = mat2.evaluate(tv);
    auto jit_out2 = jit2.evaluate(tv);
    CHECK(codegen::jit::KernelCache::instance().size() == 1);
    check_tables_match(jit_out2->view(), mat_out2->view());
  }
}

TEST_CASE(
  "nvrtc_jit - Materialization Boundaries for string and struct sub-trees match MATERIALIZE",
  "[expression_evaluator][nvrtc_jit][ticket11]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const varchar_t = logical_type::make(type_id::VARCHAR);
  auto const bigint_t  = logical_type::make(type_id::BIGINT);
  auto const int_t     = logical_type::make(type_id::INTEGER);
  auto const bool_t    = logical_type::make(type_id::BOOLEAN);
  auto const struct_t  = logical_type::make(type_id::STRUCT);

  auto make_str_col = [&](std::vector<std::string> const& rows,
                          std::vector<bool> const& valids = {},
                          bool int64_offsets              = false) {
    auto const n = static_cast<cudf::size_type>(rows.size());
    std::string chars;
    std::vector<std::int64_t> offsets(rows.size() + 1, 0);
    for (std::size_t i = 0; i < rows.size(); ++i) {
      if (valids.empty() || valids[i]) { chars += rows[i]; }
      offsets[i + 1] = static_cast<std::int64_t>(chars.size());
    }

    rmm::device_buffer chars_buf(chars.data(), chars.size(), stream, mr);
    std::unique_ptr<cudf::column> offsets_col;
    if (int64_offsets) {
      offsets_col = cudf::make_numeric_column(
        cudf::data_type{cudf::type_id::INT64}, n + 1, cudf::mask_state::UNALLOCATED, stream, mr);
      REQUIRE(cudaMemcpy(offsets_col->mutable_view().data<std::int64_t>(),
                         offsets.data(),
                         offsets.size() * sizeof(std::int64_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);
    } else {
      std::vector<std::int32_t> offsets32(offsets.begin(), offsets.end());
      offsets_col = cudf::make_numeric_column(
        cudf::data_type{cudf::type_id::INT32}, n + 1, cudf::mask_state::UNALLOCATED, stream, mr);
      REQUIRE(cudaMemcpy(offsets_col->mutable_view().data<std::int32_t>(),
                         offsets32.data(),
                         offsets32.size() * sizeof(std::int32_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);
    }

    auto mask_buf = cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr);
    cudf::size_type null_count = 0;
    if (!valids.empty()) {
      mask_buf   = cudf::create_null_mask(n, cudf::mask_state::ALL_VALID, stream, mr);
      auto* mptr = static_cast<cudf::bitmask_type*>(mask_buf.data());
      for (cudf::size_type i = 0; i < n; ++i) {
        if (!valids[i]) {
          cudf::set_null_mask(mptr, i, i + 1, false, stream);
          ++null_count;
        }
      }
    }
    return cudf::make_strings_column(
      n, std::move(offsets_col), std::move(chars_buf), null_count, std::move(mask_buf));
  };

  auto check_column_match =
    [&](auto const& self, cudf::column_view jcol, cudf::column_view mcol) -> void {
    REQUIRE(jcol.type() == mcol.type());
    REQUIRE(jcol.size() == mcol.size());
    CHECK(jcol.null_count() == mcol.null_count());
    auto const n_rows  = jcol.size();
    auto const jvalids = copy_valids_to_host(jcol);
    auto const mvalids = copy_valids_to_host(mcol);
    REQUIRE(jvalids == mvalids);

    if (jcol.type().id() == cudf::type_id::STRING) {
      auto const jstrs = copy_string_column_to_host(jcol);
      auto const mstrs = copy_string_column_to_host(mcol);
      for (cudf::size_type r = 0; r < n_rows; ++r) {
        if (jvalids[r]) {
          CAPTURE(r);
          CHECK(jstrs[r] == mstrs[r]);
        }
      }
      return;
    }

    if (jcol.type().id() == cudf::type_id::STRUCT) {
      REQUIRE(jcol.num_children() == mcol.num_children());
      for (cudf::size_type ch = 0; ch < jcol.num_children(); ++ch) {
        CAPTURE(ch);
        self(self, jcol.child(ch), mcol.child(ch));
      }
      return;
    }

    auto const elem_size = cudf::size_of(jcol.type());
    std::vector<std::uint8_t> jbytes(n_rows * elem_size);
    std::vector<std::uint8_t> mbytes(n_rows * elem_size);
    if (n_rows > 0) {
      REQUIRE(cudaMemcpy(jbytes.data(),
                         jcol.head<std::uint8_t>() + jcol.offset() * elem_size,
                         jbytes.size(),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
      REQUIRE(cudaMemcpy(mbytes.data(),
                         mcol.head<std::uint8_t>() + mcol.offset() * elem_size,
                         mbytes.size(),
                         cudaMemcpyDeviceToHost) == cudaSuccess);
    }
    for (cudf::size_type r = 0; r < n_rows; ++r) {
      if (jvalids[r]) {
        CAPTURE(r);
        CHECK(std::memcmp(
                jbytes.data() + r * elem_size, mbytes.data() + r * elem_size, elem_size) == 0);
      }
    }
  };

  auto check_tables_match = [&](cudf::table_view jit_tv, cudf::table_view mat_tv) {
    REQUIRE(jit_tv.num_columns() == mat_tv.num_columns());
    REQUIRE(jit_tv.num_rows() == mat_tv.num_rows());
    for (cudf::size_type c = 0; c < jit_tv.num_columns(); ++c) {
      CAPTURE(c);
      check_column_match(check_column_match, jit_tv.column(c), mat_tv.column(c));
    }
  };

  SECTION(
    "in-tree Materialization Boundaries (concat, ||, upper, lower, regexp_replace) fused with "
    "surrounding arithmetic, comparisons, CASE, COALESCE, strlen, and LIKE / CONTAINS")
  {
    std::vector<std::string> rows_s1 = {
      "http://www.sirius.db/path/to/q1",
      "https://nvidia.com/cudf/docs",
      "Special Requests: Handle With Care",
      "EXPRESS PACKAGES PENDING",
      "hello_world",
      "test_null_row",
      "foo_bar_baz",
      "",
    };
    std::vector<bool> valids_s1 = {true, true, true, true, true, false, true, true};

    std::vector<std::string> rows_s2 = {
      "_v1",
      "_v2",
      "_urgent",
      "_fast",
      "_suffix",
      "_kept_by_concat",
      "",
      "_nonempty",
    };
    std::vector<bool> valids_s2 = {true, false, true, true, true, true, true, true};

    auto col_s1 = make_str_col(rows_s1, valids_s1);
    auto col_s2 = make_str_col(rows_s2, valids_s2);

    // Narrowed INT16 column representing a BIGINT column (verifies in-register Carrier Restoration
    // still occurs inside the fused NVRTC kernel even when Materialization Boundaries are present!)
    std::vector<std::int16_t> narrow_vals = {10, 20, 30, 40, 50, 60, 70, 80};
    auto col_narrow                       = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT16}, 8, cudf::mask_state::UNALLOCATED, stream, mr);
    REQUIRE(cudaMemcpy(col_narrow->mutable_view().data<std::int16_t>(),
                       narrow_vals.data(),
                       8 * sizeof(std::int16_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    cudf::table_view tv{{col_s1->view(), col_s2->view(), col_narrow->view()}};

    duckdb::vector<std::unique_ptr<ast_node>> exprs;

    // 1. LIKE(upper(s1), '%SPECIAL%REQUESTS%') AND (narrow_col + 5 > 20)
    {
      std::vector<std::unique_ptr<ast_node>> up_args;
      up_args.push_back(make_ref_typed(0, varchar_t));
      auto up_node = make_func(sirius::function_id::upper, std::move(up_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> like_args;
      like_args.push_back(std::move(up_node));
      like_args.push_back(make_str_const("%SPECIAL%REQUESTS%"));
      auto like_node = make_func(sirius::function_id::like, std::move(like_args), bool_t);

      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(make_ref_typed(2, bigint_t));
      add_args.push_back(make_bigint_const(5));
      auto add_node = make_func(sirius::function_id::add, std::move(add_args), bigint_t);
      auto cmp_node =
        make_cmp(sirius::comparison_type::gt, std::move(add_node), make_bigint_const(20));

      std::vector<std::unique_ptr<ast_node>> conj_args;
      conj_args.push_back(std::move(like_node));
      conj_args.push_back(std::move(cmp_node));
      exprs.push_back(make_conj(sirius::ast::conjunction::kind::op_and, std::move(conj_args)));
    }

    // 2. CONTAINS(lower(s1), 'express packages') OR (narrow_col == 10)
    {
      std::vector<std::unique_ptr<ast_node>> lo_args;
      lo_args.push_back(make_ref_typed(0, varchar_t));
      auto lo_node = make_func(sirius::function_id::lower, std::move(lo_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> cont_args;
      cont_args.push_back(std::move(lo_node));
      cont_args.push_back(make_str_const("express packages"));
      auto cont_node = make_func(sirius::function_id::contains, std::move(cont_args), bool_t);

      auto cmp_node = make_cmp(
        sirius::comparison_type::equal, make_ref_typed(2, bigint_t), make_bigint_const(10));

      std::vector<std::unique_ptr<ast_node>> conj_args;
      conj_args.push_back(std::move(cont_node));
      conj_args.push_back(std::move(cmp_node));
      exprs.push_back(make_conj(sirius::ast::conjunction::kind::op_or, std::move(conj_args)));
    }

    // 3. strlen(concat(s1, s2, '_end')) * 2 + narrow_col
    {
      std::vector<std::unique_ptr<ast_node>> cat_args;
      cat_args.push_back(make_ref_typed(0, varchar_t));
      cat_args.push_back(make_ref_typed(1, varchar_t));
      cat_args.push_back(make_str_const("_end"));
      auto cat_node = make_func(sirius::function_id::concat, std::move(cat_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> len_args;
      len_args.push_back(std::move(cat_node));
      auto len_node = make_func(sirius::function_id::strlen, std::move(len_args), bigint_t);

      std::vector<std::unique_ptr<ast_node>> mul_args;
      mul_args.push_back(std::move(len_node));
      mul_args.push_back(make_bigint_const(2));
      auto mul_node = make_func(sirius::function_id::mul, std::move(mul_args), bigint_t);

      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(std::move(mul_node));
      add_args.push_back(make_ref_typed(2, bigint_t));
      exprs.push_back(make_func(sirius::function_id::add, std::move(add_args), bigint_t));
    }

    // 4. COALESCE(strlen(s1 || s2), -1) + narrow_col (tests || NULL propagation inside COALESCE)
    {
      std::vector<std::unique_ptr<ast_node>> cat_op_args;
      cat_op_args.push_back(make_ref_typed(0, varchar_t));
      cat_op_args.push_back(make_ref_typed(1, varchar_t));
      auto cat_op_node =
        make_func(sirius::function_id::concat_operator, std::move(cat_op_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> len_args;
      len_args.push_back(std::move(cat_op_node));
      auto len_node = make_func(sirius::function_id::strlen, std::move(len_args), int_t);

      std::vector<std::unique_ptr<ast_node>> coal_args;
      coal_args.push_back(std::move(len_node));
      coal_args.push_back(make_int_const(-1));
      auto coal_node = make_coalesce(std::move(coal_args), int_t);

      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(std::move(coal_node));
      add_args.push_back(make_ref_typed(2, bigint_t));
      exprs.push_back(make_func(sirius::function_id::add, std::move(add_args), bigint_t));
    }

    // 5. regexp_replace(s1, '^https?://(?:www\.)?([^/]+)/.*$', '\1') = 'sirius.db'
    {
      std::vector<std::unique_ptr<ast_node>> re_args;
      re_args.push_back(make_ref_typed(0, varchar_t));
      re_args.push_back(make_str_const(R"(^https?://(?:www\.)?([^/]+)/.*$)"));
      re_args.push_back(make_str_const(R"(\1)"));
      auto re_node = make_func(sirius::function_id::regexp_replace, std::move(re_args), varchar_t);

      exprs.push_back(
        make_cmp(sirius::comparison_type::equal, std::move(re_node), make_str_const("sirius.db")));
    }

    // 6. CASE WHEN regexp_replace(s1, '_.*', '') = 'foo' THEN narrow_col * 3 ELSE narrow_col END
    {
      std::vector<std::unique_ptr<ast_node>> re_args;
      re_args.push_back(make_ref_typed(0, varchar_t));
      re_args.push_back(make_str_const("_.*"));
      re_args.push_back(make_str_const(""));
      auto re_node = make_func(sirius::function_id::regexp_replace, std::move(re_args), varchar_t);

      auto cond =
        make_cmp(sirius::comparison_type::equal, std::move(re_node), make_str_const("foo"));

      std::vector<std::unique_ptr<ast_node>> mul_args;
      mul_args.push_back(make_ref_typed(2, bigint_t));
      mul_args.push_back(make_bigint_const(3));
      auto then_node = make_func(sirius::function_id::mul, std::move(mul_args), bigint_t);

      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back({std::move(cond), std::move(then_node)});
      exprs.push_back(std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_ref_typed(2, bigint_t), bigint_t}));
    }

    exp_executor mat_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
    exp_executor jit_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

    auto mat_out = mat_exec.evaluate(tv);
    auto jit_out = jit_exec.evaluate(tv);
    REQUIRE(mat_out != nullptr);
    REQUIRE(jit_out != nullptr);
    // Proves the outer fixed-width expressions ran in the fused NVRTC kernel with in-register
    // Carrier Restoration (not falling back to full-column cast_through_rep):
    CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);
    check_tables_match(jit_out->view(), mat_out->view());
  }

  SECTION(
    "top-level VARCHAR-producing expressions (substring, concat, ||, upper, lower, "
    "regexp_replace, CASE/COALESCE) and row/struct_pack alongside fixed-width expressions match "
    "MATERIALIZE")
  {
    std::vector<std::string> rows_s1 = {
      "alpha_123_beta",
      "GAMMA_456_DELTA",
      "epsilon_789",
      "null_s1",
      "short",
      "http://example.com/page",
    };
    std::vector<bool> valids_s1 = {true, true, true, false, true, true};

    std::vector<std::string> rows_s2 = {
      "_tailA",
      "_tailB",
      "_tailC",
      "_fallback",
      "_tailE",
      "_tailF",
    };
    std::vector<bool> valids_s2 = {true, false, true, true, true, false};

    auto col_s1 = make_str_col(rows_s1, valids_s1);
    auto col_s2 = make_str_col(rows_s2, valids_s2);

    // Narrowed INT16 column representing a BIGINT column
    std::vector<std::int16_t> narrow_a = {5, 15, 25, 35, 45, 55};
    std::vector<std::int16_t> narrow_b = {2, 3, 4, 5, 6, 7};
    auto col_na                        = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT16}, 6, cudf::mask_state::UNALLOCATED, stream, mr);
    auto col_nb = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT16}, 6, cudf::mask_state::UNALLOCATED, stream, mr);
    REQUIRE(cudaMemcpy(col_na->mutable_view().data<std::int16_t>(),
                       narrow_a.data(),
                       6 * sizeof(std::int16_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(col_nb->mutable_view().data<std::int16_t>(),
                       narrow_b.data(),
                       6 * sizeof(std::int16_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    cudf::table_view tv{{col_s1->view(), col_s2->view(), col_na->view(), col_nb->view()}};

    duckdb::vector<std::unique_ptr<ast_node>> exprs;

    // 0. Fixed-width compilable: (na + nb) * 10
    {
      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(make_ref_typed(2, bigint_t));
      add_args.push_back(make_ref_typed(3, bigint_t));
      auto sum_node = make_func(sirius::function_id::add, std::move(add_args), bigint_t);

      std::vector<std::unique_ptr<ast_node>> mul_args;
      mul_args.push_back(std::move(sum_node));
      mul_args.push_back(make_bigint_const(10));
      exprs.push_back(make_func(sirius::function_id::mul, std::move(mul_args), bigint_t));
    }

    // 1. Top-level substring(s1, 1, 5) -> VARCHAR
    {
      std::vector<std::unique_ptr<ast_node>> sub_args;
      sub_args.push_back(make_ref_typed(0, varchar_t));
      sub_args.push_back(make_bigint_const(1));
      sub_args.push_back(make_bigint_const(5));
      exprs.push_back(make_func(sirius::function_id::substring, std::move(sub_args), varchar_t));
    }

    // 2. Top-level concat(upper(s1), s2, '!') -> VARCHAR
    {
      std::vector<std::unique_ptr<ast_node>> up_args;
      up_args.push_back(make_ref_typed(0, varchar_t));
      auto up_node = make_func(sirius::function_id::upper, std::move(up_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> cat_args;
      cat_args.push_back(std::move(up_node));
      cat_args.push_back(make_ref_typed(1, varchar_t));
      cat_args.push_back(make_str_const("!"));
      exprs.push_back(make_func(sirius::function_id::concat, std::move(cat_args), varchar_t));
    }

    // 3. Top-level lower(s1) || s2 -> VARCHAR
    {
      std::vector<std::unique_ptr<ast_node>> lo_args;
      lo_args.push_back(make_ref_typed(0, varchar_t));
      auto lo_node = make_func(sirius::function_id::lower, std::move(lo_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> op_args;
      op_args.push_back(std::move(lo_node));
      op_args.push_back(make_ref_typed(1, varchar_t));
      exprs.push_back(
        make_func(sirius::function_id::concat_operator, std::move(op_args), varchar_t));
    }

    // 4. Top-level regexp_replace(s1, '[0-9]+', 'NUM') -> VARCHAR
    {
      std::vector<std::unique_ptr<ast_node>> re_args;
      re_args.push_back(make_ref_typed(0, varchar_t));
      re_args.push_back(make_str_const("[0-9]+"));
      re_args.push_back(make_str_const("NUM"));
      exprs.push_back(
        make_func(sirius::function_id::regexp_replace, std::move(re_args), varchar_t));
    }

    // 5. Top-level CASE WHEN (na * nb > 50) THEN upper(s1) ELSE COALESCE(s2, 'NONE') END -> VARCHAR
    {
      std::vector<std::unique_ptr<ast_node>> mul_args;
      mul_args.push_back(make_ref_typed(2, bigint_t));
      mul_args.push_back(make_ref_typed(3, bigint_t));
      auto prod_node = make_func(sirius::function_id::mul, std::move(mul_args), bigint_t);
      auto when_cond =
        make_cmp(sirius::comparison_type::gt, std::move(prod_node), make_bigint_const(50));

      std::vector<std::unique_ptr<ast_node>> up_args;
      up_args.push_back(make_ref_typed(0, varchar_t));
      auto then_node = make_func(sirius::function_id::upper, std::move(up_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> coal_args;
      coal_args.push_back(make_ref_typed(1, varchar_t));
      coal_args.push_back(make_str_const("NONE"));
      auto else_node = make_coalesce(std::move(coal_args), varchar_t);

      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back({std::move(when_cond), std::move(then_node)});
      exprs.push_back(std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), std::move(else_node), varchar_t}));
    }

    // 6. Top-level struct_pack(na + nb, na * 2, upper(s1)) -> STRUCT
    {
      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(make_ref_typed(2, bigint_t));
      add_args.push_back(make_ref_typed(3, bigint_t));
      auto f0 = make_func(sirius::function_id::add, std::move(add_args), bigint_t);

      std::vector<std::unique_ptr<ast_node>> mul_args;
      mul_args.push_back(make_ref_typed(2, bigint_t));
      mul_args.push_back(make_bigint_const(2));
      auto f1 = make_func(sirius::function_id::mul, std::move(mul_args), bigint_t);

      std::vector<std::unique_ptr<ast_node>> up_args;
      up_args.push_back(make_ref_typed(0, varchar_t));
      auto f2 = make_func(sirius::function_id::upper, std::move(up_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> sp_args;
      sp_args.push_back(std::move(f0));
      sp_args.push_back(std::move(f1));
      sp_args.push_back(std::move(f2));
      exprs.push_back(make_func(sirius::function_id::struct_pack, std::move(sp_args), struct_t));
    }

    // 7. Top-level row(na - nb, lower(s2)) -> STRUCT
    {
      std::vector<std::unique_ptr<ast_node>> sub_args;
      sub_args.push_back(make_ref_typed(2, bigint_t));
      sub_args.push_back(make_ref_typed(3, bigint_t));
      auto r0 = make_func(sirius::function_id::sub, std::move(sub_args), bigint_t);

      std::vector<std::unique_ptr<ast_node>> lo_args;
      lo_args.push_back(make_ref_typed(1, varchar_t));
      auto r1 = make_func(sirius::function_id::lower, std::move(lo_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> row_args;
      row_args.push_back(std::move(r0));
      row_args.push_back(std::move(r1));
      exprs.push_back(make_func(sirius::function_id::row, std::move(row_args), struct_t));
    }

    // 8. Second fixed-width compilable with in-tree boundary: strlen(upper(s1)) + na
    {
      std::vector<std::unique_ptr<ast_node>> up_args;
      up_args.push_back(make_ref_typed(0, varchar_t));
      auto up_node = make_func(sirius::function_id::upper, std::move(up_args), varchar_t);

      std::vector<std::unique_ptr<ast_node>> len_args;
      len_args.push_back(std::move(up_node));
      auto len_node = make_func(sirius::function_id::strlen, std::move(len_args), bigint_t);

      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(std::move(len_node));
      add_args.push_back(make_ref_typed(2, bigint_t));
      exprs.push_back(make_func(sirius::function_id::add, std::move(add_args), bigint_t));
    }

    exp_executor mat_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
    exp_executor jit_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

    // Run twice to also verify temporary columns are released cleanly between evaluations!
    for (int iter = 0; iter < 2; ++iter) {
      CAPTURE(iter);
      auto mat_out = mat_exec.evaluate(tv);
      auto jit_out = jit_exec.evaluate(tv);
      REQUIRE(mat_out != nullptr);
      REQUIRE(jit_out != nullptr);
      // Both fixed-width root expressions AND the fixed-width child expressions of CASE /
      // struct_pack / row evaluated via NVRTC_JIT with in-register Carrier Restoration:
      CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);
      check_tables_match(jit_out->view(), mat_out->view());
    }
  }
}

TEST_CASE("nvrtc_jit - word-wise LIKE matches up to the last character byte of a column",
          "[expression_evaluator][nvrtc_jit][like_swar]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const varchar_t = logical_type::make(type_id::VARCHAR);
  auto const bool_t    = logical_type::make(type_id::BOOLEAN);

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  auto const add_match = [&](sirius::function_id fid, std::string const& constant) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, varchar_t));
    args.push_back(make_str_const(constant));
    exprs.push_back(make_func(fid, std::move(args), bool_t));
  };
  add_match(sirius::function_id::contains, "needle");
  add_match(sirius::function_id::like, "%ne%dle%");
  add_match(sirius::function_id::contains, "le");
  add_match(sirius::function_id::like, "%twelve-bytes%le%");
  auto const expected_of = [](std::string const& s) {
    auto const twelve = s.find("twelve-bytes");
    return std::array<bool, 4>{
      s.find("needle") != std::string::npos,
      s.find("needle") != std::string::npos,
      s.find("le") != std::string::npos,
      twelve != std::string::npos && s.find("le", twelve + 12) != std::string::npos};
  };

  auto const expect_matches = [&](cudf::column_view const& col, std::span<std::string const> strs) {
    cudf::table_view tv{{col}};
    exp_executor jit_exec(exprs,
                          mr,
                          stream,
                          sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT},
                          exp_executor::default_min_ast_size,
                          /*like_swar_fastpath=*/true);
    auto const out = jit_exec.evaluate(tv);
    REQUIRE(out->num_rows() == static_cast<cudf::size_type>(strs.size()));
    for (cudf::size_type c = 0; c < out->num_columns(); ++c) {
      auto const hits = copy_bool_column_to_host(out->view().column(c));
      for (std::size_t r = 0; r < strs.size(); ++r) {
        CAPTURE(c, r, strs[r]);
        CHECK((hits[r] != 0) == expected_of(strs[r])[static_cast<std::size_t>(c)]);
      }
    }
  };

  SECTION("a column of one string shorter than or just past one word")
  {
    // 2 to 9 character bytes in the whole column: its only word, or its second, is cut short.
    auto const len = GENERATE(as<std::size_t>{}, 2, 3, 4, 5, 6, 7, 8, 9);
    CAPTURE(len);
    for (std::string const& ending : {std::string{"le"}, std::string{"lx"}}) {
      std::vector<std::string> const strs{std::string(len - 2, 'e') + ending};
      auto const col = make_bulk_strings(strs, {}, stream, mr);
      expect_matches(col->view(), strs);
    }
  }

  SECTION("a match that ends at the last character byte, for every length of the last word")
  {
    // `tail` is the number of character bytes in the column's last 8-byte word (0: a whole word).
    // The last row ends with the literal, so the match's final bytes come from that word: a word
    // put together wrongly at any `tail` changes a result. The sliced column drops the last row,
    // which moves the end of the characters into the row before it. Results cannot show whether a
    // byte at or after the end of the characters was loaded, because a match that runs past the
    // end of its row is rejected whatever those bytes hold.
    auto const tail = GENERATE(as<std::size_t>{}, 0, 1, 2, 3, 4, 5, 6, 7);
    CAPTURE(tail);
    std::vector<std::string> strs{
      "", "twelve-bytes then needle", "no match here", "twelve-bytes", "xxneed", "le-needle"};
    std::size_t chars = 0;
    for (auto const& s : strs) {
      chars += s.size();
    }
    strs.front()   = std::string((8 + tail - chars % 8) % 8, 'p');
    auto const col = make_bulk_strings(strs, {}, stream, mr);
    expect_matches(col->view(), strs);

    auto const sliced =
      cudf::slice(col->view(), {0, static_cast<cudf::size_type>(strs.size()) - 1}, stream);
    expect_matches(sliced.front(), std::span{strs}.first(strs.size() - 1));
  }
}

TEST_CASE(
  "nvrtc_jit - SWAR LIKE with multi-chunk literals and four literals matches the generic matcher",
  "[expression_evaluator][nvrtc_jit][swar_like]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const varchar_t = logical_type::make(type_id::VARCHAR);
  auto const bool_t    = logical_type::make(type_id::BOOLEAN);

  // Literal lengths of 9, 25 and 32 bytes (2, 4 and 4 chunks of the SWAR verifier), near misses
  // in a later chunk, a literal ending exactly at the string end and one cut short by a byte, and
  // a varying prefix so literals start at every alignment within an 8-byte word.
  std::string const lit25          = "the-quick-brown-fox-jumps";
  std::string const lit32          = "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345";
  constexpr cudf::size_type n_rows = 3'000;
  std::vector<std::string> rows(n_rows);
  std::vector<bool> valids(n_rows, true);
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    std::string const pad(static_cast<std::size_t>(i % 13), 'x');
    switch (i % 9) {
      case 0: rows[i] = pad + lit25 + "-tail"; break;
      case 1: rows[i] = pad + "the-quick-brown-fox-jumpz-tail"; break;
      case 2: rows[i] = pad + "alpha...beta...gamma...delta"; break;
      case 3: rows[i] = pad + "alpha beta gamma"; break;
      case 4: rows[i] = pad + lit32; break;
      case 5: rows[i] = pad + lit32.substr(0, 31); break;
      case 6: rows[i] = pad + "zz-nine-byte-" + lit25; break;
      case 7: rows[i] = ""; break;
      default: rows[i] = pad + "nine-byte" + pad; break;
    }
    if (i % 17 == 0) { valids[i] = false; }
  }
  auto col = make_bulk_strings(rows, valids, stream, mr);
  cudf::table_view tv{{col->view()}};

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  auto add_match = [&](sirius::function_id fid, std::string const& pattern) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, varchar_t));
    args.push_back(make_str_const(pattern));
    exprs.push_back(make_func(fid, std::move(args), bool_t));
  };
  std::vector<std::string> const patterns{"%" + lit25 + "%",
                                          "%alpha%beta%gamma%delta%",
                                          "%" + lit32 + "%",
                                          "%nine-byte%",
                                          "%nine-byte%" + lit25 + "%",
                                          "%brown-fox%alpha%",
                                          "%xx%nine%byte%xx%"};
  for (std::string const& pat : patterns) {
    add_match(sirius::function_id::like, pat);
    add_match(sirius::function_id::not_like, pat);
  }
  add_match(sirius::function_id::contains, "quick-brown-fox-jumps");
  add_match(sirius::function_id::contains, lit32);

  // The generated kernel binds one SWAR descriptor per pattern when the fast path is enabled.
  {
    sirius::nvrtc::translation_context ctx(tv, nullptr, sirius::nvrtc::like_policy{true});
    (void)ctx.produce(*exprs[0]);
    (void)ctx.produce(*exprs[2]);
    (void)ctx.produce(*exprs.back());
    CHECK(ctx.like_patterns().size() == 3);
    CHECK(ctx.like_patterns()[0].descriptor.literals[0].nchunks == 4);
    CHECK(ctx.like_patterns()[1].descriptor.n == 4);
  }

  // Reference: cudf::strings::like (the SWAR fast path disabled on the materialize side).
  exp_executor mat_exec(exprs,
                        mr,
                        stream,
                        sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE},
                        exp_executor::default_min_ast_size,
                        /*like_swar_fastpath=*/false);
  exp_executor jit_exec(exprs,
                        mr,
                        stream,
                        sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT},
                        exp_executor::default_min_ast_size,
                        /*like_swar_fastpath=*/true);
  auto mat_out = mat_exec.evaluate(tv);
  auto jit_out = jit_exec.evaluate(tv);
  expect_tables_equal(jit_out->view(), mat_out->view());

  // The row kinds 0 and 6 (and only those) contain the 25-byte literal.
  auto const hit25 = copy_bool_column_to_host(jit_out->view().column(0));
  auto const jv    = copy_valids_to_host(jit_out->view().column(0));
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    if (!jv[i]) { continue; }
    bool const expected = (i % 9 == 0) || (i % 9 == 6);
    if ((hit25[i] != 0) != expected) { FAIL("row " << i << " SWAR 25-byte literal mismatch"); }
  }
}
