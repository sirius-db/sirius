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
 * @file test_nvrtc_arithmetic.cpp
 * @brief `NVRTC_JIT` integer, DECIMAL, HUGEINT and floating-point arithmetic: results, the limits
 * of every type, overflow and division by zero, and TRY.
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
#include <expression_evaluator/nvrtc/translation_context.hpp>
#include <helper/logical_type.hpp>
#include <sirius/exception.hpp>

// cudf, etc.
#include <cudf/column/column_factories.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/utilities/type_dispatcher.hpp>

#include <cuda_runtime_api.h>

// standard library
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace sirius::expr_test;
using sirius::logical_type;
using sirius::type_id;
using sirius::test::make_bulk_column;

TEST_CASE("nvrtc_jit - binary arithmetic, abs, round, and constant_or_null match MATERIALIZE",
          "[expression_evaluator][nvrtc_jit][ticket6]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  // Column 0: nullable INT32 (with Carrier Restoration from INT16!)
  // Column 1: non-nullable INT32
  // Column 2: nullable DOUBLE
  std::vector<std::int16_t> col0_vals = {10, -25, 0, 100, -7, 42};
  std::vector<bool> col0_valids       = {true, true, false, true, true, false};
  std::vector<std::int32_t> col1_vals = {3, 4, 5, -10, 2, 7};
  std::vector<double> col2_vals       = {2.675, -2.675, 123.456, 0.0, -98.765, 1.005};
  std::vector<bool> col2_valids       = {true, true, true, false, true, true};
  auto const n_rows                   = static_cast<cudf::size_type>(col0_vals.size());

  auto mask0             = cudf::create_null_mask(n_rows, cudf::mask_state::ALL_VALID, stream, mr);
  auto* mptr0            = static_cast<cudf::bitmask_type*>(mask0.data());
  cudf::size_type nulls0 = 0;
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    if (!col0_valids[i]) {
      cudf::set_null_mask(mptr0, i, i + 1, false, stream);
      ++nulls0;
    }
  }
  auto col0 = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT16}, n_rows, std::move(mask0), nulls0, stream, mr);
  REQUIRE(cudaMemcpy(col0->mutable_view().data<std::int16_t>(),
                     col0_vals.data(),
                     n_rows * sizeof(std::int16_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);

  auto col1 = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, n_rows, cudf::mask_state::UNALLOCATED, stream, mr);
  REQUIRE(cudaMemcpy(col1->mutable_view().data<std::int32_t>(),
                     col1_vals.data(),
                     n_rows * sizeof(std::int32_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);

  auto mask2             = cudf::create_null_mask(n_rows, cudf::mask_state::ALL_VALID, stream, mr);
  auto* mptr2            = static_cast<cudf::bitmask_type*>(mask2.data());
  cudf::size_type nulls2 = 0;
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    if (!col2_valids[i]) {
      cudf::set_null_mask(mptr2, i, i + 1, false, stream);
      ++nulls2;
    }
  }
  auto col2 = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::FLOAT64}, n_rows, std::move(mask2), nulls2, stream, mr);
  REQUIRE(cudaMemcpy(col2->mutable_view().data<double>(),
                     col2_vals.data(),
                     n_rows * sizeof(double),
                     cudaMemcpyHostToDevice) == cudaSuccess);

  cudf::table_view tv{{col0->view(), col1->view(), col2->view()}};

  auto const int_t = logical_type::make(type_id::INTEGER);
  auto const dbl_t = logical_type::make(type_id::DOUBLE);

  auto make_bin = [&](sirius::function_id fid,
                      std::unique_ptr<ast_node> l,
                      std::unique_ptr<ast_node> r,
                      logical_type ret) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(std::move(l));
    args.push_back(std::move(r));
    return make_func(fid, std::move(args), ret);
  };

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  // 0: col0 (narrowed INT16->INT32) + col1
  exprs.push_back(
    make_bin(sirius::function_id::add, make_ref_typed(0, int_t), make_ref_typed(1, int_t), int_t));
  // 1: col0 - col1
  exprs.push_back(
    make_bin(sirius::function_id::sub, make_ref_typed(0, int_t), make_ref_typed(1, int_t), int_t));
  // 2: col0 * col1
  exprs.push_back(
    make_bin(sirius::function_id::mul, make_ref_typed(0, int_t), make_ref_typed(1, int_t), int_t));
  // 3: col0 // col1
  exprs.push_back(make_bin(
    sirius::function_id::int_div, make_ref_typed(0, int_t), make_ref_typed(1, int_t), int_t));
  // 4: col0 % col1
  exprs.push_back(
    make_bin(sirius::function_id::mod, make_ref_typed(0, int_t), make_ref_typed(1, int_t), int_t));
  // 5: abs(col0)
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, int_t));
    exprs.push_back(make_func(sirius::function_id::abs, std::move(args), int_t));
  }
  // 6: round(col2, 2)
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(2, dbl_t));
    args.push_back(make_int_const(2));
    exprs.push_back(make_func(sirius::function_id::round, std::move(args), dbl_t));
  }
  // 7: round(col2, -1)
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(2, dbl_t));
    args.push_back(make_int_const(-1));
    exprs.push_back(make_func(sirius::function_id::round, std::move(args), dbl_t));
  }
  // 8: constant_or_null(777, col0, col2)
  {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_int_const(777));
    args.push_back(make_ref_typed(0, int_t));
    args.push_back(make_ref_typed(2, dbl_t));
    exprs.push_back(make_func(sirius::function_id::constant_or_null, std::move(args), int_t));
  }

  exp_executor mat_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
  auto mat_out = mat_exec.evaluate(tv);
  REQUIRE(mat_out != nullptr);
  CHECK(mat_exec.restored_reference_cast_count_for_testing() == 1);

  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto jit_out = jit_exec.evaluate(tv);
  REQUIRE(jit_out != nullptr);
  // NVRTC_JIT restores col0 inline in registers!
  CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);

  REQUIRE(jit_out->num_columns() == mat_out->num_columns());
  for (cudf::size_type c = 0; c < jit_out->num_columns(); ++c) {
    CAPTURE(c);
    auto const jcol = jit_out->view().column(c);
    auto const mcol = mat_out->view().column(c);
    REQUIRE(jcol.type() == mcol.type());
    CHECK(jcol.null_count() == mcol.null_count());
    auto const jvalids = copy_valids_to_host(jcol);
    auto const mvalids = copy_valids_to_host(mcol);
    REQUIRE(jvalids == mvalids);
    if (jcol.type().id() == cudf::type_id::INT32) {
      auto const jv = copy_column_to_host<std::int32_t>(jcol);
      auto const mv = copy_column_to_host<std::int32_t>(mcol);
      for (std::size_t r = 0; r < jv.size(); ++r) {
        if (jvalids[r]) { CHECK(jv[r] == mv[r]); }
      }
    } else if (jcol.type().id() == cudf::type_id::FLOAT64) {
      auto const jv = copy_column_to_host<double>(jcol);
      auto const mv = copy_column_to_host<double>(mcol);
      for (std::size_t r = 0; r < jv.size(); ++r) {
        if (jvalids[r]) { CHECK(jv[r] == mv[r]); }
      }
    }
  }
}

TEST_CASE(
  "nvrtc_jit - checked integer overflow throws invalid_input_exception and TRY suppresses it",
  "[expression_evaluator][nvrtc_jit][ticket6]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t   = logical_type::make(type_id::INTEGER);
  auto const int_min = std::numeric_limits<std::int32_t>::min();
  auto const int_max = std::numeric_limits<std::int32_t>::max();

  auto eval_two_col = [&](std::vector<std::int32_t> const& a_vals,
                          std::vector<bool> const& a_valids,
                          std::vector<std::int32_t> const& b_vals,
                          std::vector<bool> const& b_valids,
                          ast_node const& expr) {
    auto batch = make_two_int32_batch_with_nulls(*space, a_vals, a_valids, b_vals, b_valids);
    auto ro    = batch->to_read_only();
    auto tv    = ro.get_data()->cast<gpu_table_representation>().get_table_view();
    exp_executor exec(
      expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    return exec.evaluate(tv);
  };

  auto make_bin = [&](sirius::function_id fid) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, int_t));
    args.push_back(make_ref_typed(1, int_t));
    return make_func(fid, std::move(args), int_t);
  };

  SECTION("signed add overflow throws on valid row, ignored on NULL row, suppressed by TRY")
  {
    auto add_expr = make_bin(sirius::function_id::add);
    REQUIRE_THROWS_AS(eval_two_col({10, int_max}, {true, true}, {5, 1}, {true, true}, *add_expr),
                      sirius::invalid_input_exception);

    // When the overflowing row is NULL, no exception is thrown!
    auto null_out = eval_two_col({10, int_max}, {true, false}, {5, 1}, {true, true}, *add_expr);
    CHECK(null_out->view().column(0).null_count() == 1);
    CHECK(copy_column_to_host<std::int32_t>(null_out->view().column(0))[0] == 15);

    // When wrapped in TRY, the overflowing row becomes NULL and valid rows are preserved!
    auto try_expr =
      make_unary(sirius::ast::unary_op::kind::op_try, make_bin(sirius::function_id::add));
    auto try_out =
      eval_two_col({10, int_max, -5}, {true, true, true}, {5, 1, 2}, {true, true, true}, *try_expr);
    CHECK(try_out->view().column(0).null_count() == 1);
    CHECK(copy_valids_to_host(try_out->view().column(0)) == std::vector<bool>{true, false, true});
    auto const try_vals = copy_column_to_host<std::int32_t>(try_out->view().column(0));
    CHECK(try_vals[0] == 15);
    CHECK(try_vals[2] == -3);
  }

  SECTION("signed sub, mul, INT_MIN / -1, INT_MIN % -1 and abs(INT_MIN) overflow")
  {
    auto sub_expr = make_bin(sirius::function_id::sub);
    REQUIRE_THROWS_AS(eval_two_col({int_min}, {true}, {1}, {true}, *sub_expr),
                      sirius::invalid_input_exception);

    auto mul_expr = make_bin(sirius::function_id::mul);
    REQUIRE_THROWS_AS(eval_two_col({int_min}, {true}, {-1}, {true}, *mul_expr),
                      sirius::invalid_input_exception);

    auto div_expr = make_bin(sirius::function_id::div);
    REQUIRE_THROWS_AS(eval_two_col({int_min}, {true}, {-1}, {true}, *div_expr),
                      sirius::invalid_input_exception);

    auto idiv_expr = make_bin(sirius::function_id::int_div);
    REQUIRE_THROWS_AS(eval_two_col({int_min}, {true}, {-1}, {true}, *idiv_expr),
                      sirius::invalid_input_exception);

    // DuckDB raises for INT_MIN % -1 as it does for INT_MIN / -1, although the remainder is 0; the
    // hardware % must not trap either way.
    auto mod_expr = make_bin(sirius::function_id::mod);
    REQUIRE_THROWS_AS(eval_two_col({int_min}, {true}, {-1}, {true}, *mod_expr),
                      sirius::invalid_input_exception);
    auto mod_out =
      eval_two_col({int_min, int_min + 1}, {true, true}, {1, -1}, {true, true}, *mod_expr);
    CHECK(mod_out->view().column(0).null_count() == 0);
    CHECK(copy_column_to_host<std::int32_t>(mod_out->view().column(0)) ==
          std::vector<std::int32_t>{0, 0});

    // abs(INT_MIN) throws, TRY(abs(INT_MIN)) yields NULL
    std::vector<std::unique_ptr<ast_node>> abs_args;
    abs_args.push_back(make_ref_typed(0, int_t));
    auto abs_expr = make_func(sirius::function_id::abs, std::move(abs_args), int_t);
    REQUIRE_THROWS_AS(eval_two_col({-42, int_min}, {true, true}, {0, 0}, {true, true}, *abs_expr),
                      sirius::invalid_input_exception);

    std::vector<std::unique_ptr<ast_node>> try_abs_args;
    try_abs_args.push_back(make_ref_typed(0, int_t));
    auto try_abs     = make_unary(sirius::ast::unary_op::kind::op_try,
                              make_func(sirius::function_id::abs, std::move(try_abs_args), int_t));
    auto try_abs_out = eval_two_col({-42, int_min}, {true, true}, {0, 0}, {true, true}, *try_abs);
    CHECK(try_abs_out->view().column(0).null_count() == 1);
    CHECK(copy_valids_to_host(try_abs_out->view().column(0)) == std::vector<bool>{true, false});
    CHECK(copy_column_to_host<std::int32_t>(try_abs_out->view().column(0))[0] == 42);
  }

  SECTION("unsigned integer overflow on add, sub, mul throws and TRY suppresses it")
  {
    auto const u64_t               = logical_type::make(type_id::UBIGINT);
    std::vector<std::uint64_t> u_a = {10ULL, std::numeric_limits<std::uint64_t>::max()};
    std::vector<std::uint64_t> u_b = {20ULL, 1ULL};
    auto col_a                     = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::UINT64}, 2, cudf::mask_state::UNALLOCATED, stream, mr);
    auto col_b = cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::UINT64}, 2, cudf::mask_state::UNALLOCATED, stream, mr);
    REQUIRE(cudaMemcpy(col_a->mutable_view().data<std::uint64_t>(),
                       u_a.data(),
                       2 * sizeof(std::uint64_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    REQUIRE(cudaMemcpy(col_b->mutable_view().data<std::uint64_t>(),
                       u_b.data(),
                       2 * sizeof(std::uint64_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    cudf::table_view tv{{col_a->view(), col_b->view()}};

    auto make_u64_bin = [&](sirius::function_id fid) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, u64_t));
      args.push_back(make_ref_typed(1, u64_t));
      return make_func(fid, std::move(args), u64_t);
    };

    auto u_add = make_u64_bin(sirius::function_id::add);
    exp_executor exec_add(
      *u_add, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    REQUIRE_THROWS_AS(exec_add.evaluate(tv), sirius::invalid_input_exception);

    // Sub underflow: 10 - 20 on unsigned!
    auto u_sub = make_u64_bin(sirius::function_id::sub);
    exp_executor exec_sub(
      *u_sub, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    REQUIRE_THROWS_AS(exec_sub.evaluate(tv), sirius::invalid_input_exception);

    auto try_sub =
      make_unary(sirius::ast::unary_op::kind::op_try, make_u64_bin(sirius::function_id::sub));
    exp_executor exec_try_sub(
      *try_sub, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    auto out_sub = exec_try_sub.evaluate(tv);
    CHECK(out_sub->view().column(0).null_count() == 1);
    CHECK(copy_valids_to_host(out_sub->view().column(0)) == std::vector<bool>{false, true});
    CHECK(copy_column_to_host<std::uint64_t>(out_sub->view().column(0))[1] ==
          std::numeric_limits<std::uint64_t>::max() - 1ULL);

    // Mul overflow: UINT64_MAX * 2 on unsigned!
    std::vector<std::uint64_t> u_m = {2ULL, 2ULL};
    REQUIRE(cudaMemcpy(col_b->mutable_view().data<std::uint64_t>(),
                       u_m.data(),
                       2 * sizeof(std::uint64_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);
    auto u_mul = make_u64_bin(sirius::function_id::mul);
    exp_executor exec_mul(
      *u_mul, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    REQUIRE_THROWS_AS(exec_mul.evaluate(tv), sirius::invalid_input_exception);

    auto try_mul =
      make_unary(sirius::ast::unary_op::kind::op_try, make_u64_bin(sirius::function_id::mul));
    exp_executor exec_try_mul(
      *try_mul, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    auto out_mul = exec_try_mul.evaluate(tv);
    CHECK(out_mul->view().column(0).null_count() == 1);
    CHECK(copy_valids_to_host(out_mul->view().column(0)) == std::vector<bool>{true, false});
    CHECK(copy_column_to_host<std::uint64_t>(out_mul->view().column(0))[0] == 20ULL);
  }

  SECTION("signed integer overflow across INT8, INT16, and INT64")
  {
    auto check_int_type = [&]<typename T>(type_id tid, cudf::type_id cid) {
      auto const lt     = logical_type::make(tid);
      std::vector<T> va = {T{5}, std::numeric_limits<T>::max(), std::numeric_limits<T>::min()};
      std::vector<T> vb = {T{3}, T{2}, T{-1}};
      auto ca           = cudf::make_numeric_column(
        cudf::data_type{cid}, 3, cudf::mask_state::UNALLOCATED, stream, mr);
      auto cb = cudf::make_numeric_column(
        cudf::data_type{cid}, 3, cudf::mask_state::UNALLOCATED, stream, mr);
      REQUIRE(cudaMemcpy(
                ca->mutable_view().data<T>(), va.data(), 3 * sizeof(T), cudaMemcpyHostToDevice) ==
              cudaSuccess);
      REQUIRE(cudaMemcpy(
                cb->mutable_view().data<T>(), vb.data(), 3 * sizeof(T), cudaMemcpyHostToDevice) ==
              cudaSuccess);
      cudf::table_view tv_t{{ca->view(), cb->view()}};

      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(make_ref_typed(0, lt));
      add_args.push_back(make_ref_typed(1, lt));
      auto add_node = make_func(sirius::function_id::add, std::move(add_args), lt);
      exp_executor exec_a(
        *add_node, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      REQUIRE_THROWS_AS(exec_a.evaluate(tv_t), sirius::invalid_input_exception);

      std::vector<std::unique_ptr<ast_node>> try_add_args;
      try_add_args.push_back(make_ref_typed(0, lt));
      try_add_args.push_back(make_ref_typed(1, lt));
      auto try_add_node =
        make_unary(sirius::ast::unary_op::kind::op_try,
                   make_func(sirius::function_id::add, std::move(try_add_args), lt));
      exp_executor exec_ta(
        *try_add_node, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      auto out_ta = exec_ta.evaluate(tv_t);
      CHECK(out_ta->view().column(0).null_count() == 2);
      CHECK(copy_valids_to_host(out_ta->view().column(0)) == std::vector<bool>{true, false, false});
      CHECK(copy_column_to_host<T>(out_ta->view().column(0))[0] == T{8});
    };

    check_int_type.template operator()<std::int8_t>(type_id::TINYINT, cudf::type_id::INT8);
    check_int_type.template operator()<std::int16_t>(type_id::SMALLINT, cudf::type_id::INT16);
    check_int_type.template operator()<std::int64_t>(type_id::BIGINT, cudf::type_id::INT64);
  }
}

TEST_CASE("TRY is not implemented and compiles no NVRTC kernel outside nvrtc_jit",
          "[expression_evaluator][nvrtc_jit][try]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t = logical_type::make(type_id::INTEGER);
  auto batch       = make_two_int32_batch_with_nulls(
    *space, {10, std::numeric_limits<std::int32_t>::max()}, {true, true}, {5, 1}, {true, true});
  auto ro = batch->to_read_only();
  auto tv = ro.get_data()->cast<gpu_table_representation>().get_table_view();

  std::vector<std::unique_ptr<ast_node>> args;
  args.push_back(make_ref_typed(0, int_t));
  args.push_back(make_ref_typed(1, int_t));
  auto const try_expr = make_unary(sirius::ast::unary_op::kind::op_try,
                                   make_func(sirius::function_id::add, std::move(args), int_t));

  for (auto const strategy : sirius::all_expression_evaluator_strategies) {
    if (strategy == exp_strategy_enum::NVRTC_JIT) { continue; }
    DYNAMIC_SECTION("strategy " << sirius::strategy_to_string(strategy))
    {
      // Start from an empty cache so that any NVRTC compilation, even of a kernel built by an
      // earlier test, shows up as a cache entry.
      codegen::jit::KernelCache::instance().clear();
      exp_executor exec(*try_expr, mr, stream, sirius::expression_query_policy{strategy});
      REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::not_implemented_exception);
      CHECK(codegen::jit::KernelCache::instance().size() == 0);
    }
  }
}

TEST_CASE("nvrtc_jit - DECIMAL(32/64/128) arithmetic, scale alignment, and comparisons",
          "[expression_evaluator][nvrtc_jit][ticket8][decimal]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  SECTION("DECIMAL32, DECIMAL64, DECIMAL128 arithmetic (+, -, *, /, %, abs) and TPC-H Q1 shape")
  {
    // Col 0: DECIMAL32(8, 2) narrowed carrier inside a DECIMAL(15, 2) (DECIMAL64) logical column!
    // Col 1: DECIMAL64(18, 2)
    // Col 2: DECIMAL128(38, 2)
    std::vector<std::int32_t> col0_vals = {10000, -2500, 0, 50000};
    std::vector<std::int64_t> col1_vals = {5, 10, 15, 20};
    std::vector<__int128_t> col2_vals   = {100, -200, 300, 400};
    auto const n_rows                   = static_cast<cudf::size_type>(col0_vals.size());

    auto col0 = cudf::make_fixed_point_column(cudf::data_type{cudf::type_id::DECIMAL32, -2},
                                              n_rows,
                                              cudf::mask_state::UNALLOCATED,
                                              stream,
                                              mr);
    REQUIRE(cudaMemcpy(col0->mutable_view().data<std::int32_t>(),
                       col0_vals.data(),
                       n_rows * sizeof(std::int32_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    auto col1 = cudf::make_fixed_point_column(cudf::data_type{cudf::type_id::DECIMAL64, -2},
                                              n_rows,
                                              cudf::mask_state::UNALLOCATED,
                                              stream,
                                              mr);
    REQUIRE(cudaMemcpy(col1->mutable_view().data<std::int64_t>(),
                       col1_vals.data(),
                       n_rows * sizeof(std::int64_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    auto col2 = cudf::make_fixed_point_column(cudf::data_type{cudf::type_id::DECIMAL128, -2},
                                              n_rows,
                                              cudf::mask_state::UNALLOCATED,
                                              stream,
                                              mr);
    REQUIRE(cudaMemcpy(col2->mutable_view().data<__int128_t>(),
                       col2_vals.data(),
                       n_rows * sizeof(__int128_t),
                       cudaMemcpyHostToDevice) == cudaSuccess);

    cudf::table_view tv{{col0->view(), col1->view(), col2->view()}};

    auto const dec32_t  = logical_type::make_decimal(8, 2);
    auto const dec64_2  = logical_type::make_decimal(18, 2);
    auto const dec64_4  = logical_type::make_decimal(18, 4);
    auto const dec128_2 = logical_type::make_decimal(38, 2);

    auto make_bin = [&](sirius::function_id fid,
                        std::unique_ptr<ast_node> l,
                        std::unique_ptr<ast_node> r,
                        logical_type ret) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(std::move(l));
      args.push_back(std::move(r));
      return make_func(fid, std::move(args), ret);
    };

    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    // 0: DECIMAL32 add: col0 (as dec32) + 0.50
    exprs.push_back(make_bin(
      sirius::function_id::add, make_ref_typed(0, dec32_t), make_dec32_const(50, 8, 2), dec32_t));
    // 1: DECIMAL64 TPC-H Q1 shape: col0 (restored from dec32 to dec64) * (1.00 - col1) ->
    // DECIMAL(18, 4)
    exprs.push_back(make_bin(sirius::function_id::mul,
                             make_ref_typed(0, dec64_2),
                             make_bin(sirius::function_id::sub,
                                      make_dec64_const(100, 18, 2),
                                      make_ref_typed(1, dec64_2),
                                      dec64_2),
                             dec64_4));
    // 2: DECIMAL64 div: col0 (as dec64_2) / 2 (scale 0) -> dec64_2
    exprs.push_back(make_bin(
      sirius::function_id::div, make_ref_typed(0, dec64_2), make_dec64_const(2, 18, 0), dec64_2));
    // 2b: DECIMAL64 div with output scale != s_l - s_r: col0 (scale 2) / 2 (scale 0) -> dec64_4
    // (scale 4)
    exprs.push_back(make_bin(
      sirius::function_id::div, make_ref_typed(0, dec64_2), make_dec64_const(2, 18, 0), dec64_4));
    // 3: DECIMAL64 mod: col0 (as dec64_2) % 0.07 -> dec64_2
    exprs.push_back(make_bin(
      sirius::function_id::mod, make_ref_typed(0, dec64_2), make_dec64_const(7, 18, 2), dec64_2));
    // 4: DECIMAL64 abs: abs(col0)
    {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, dec64_2));
      exprs.push_back(make_func(sirius::function_id::abs, std::move(args), dec64_2));
    }
    // 5: DECIMAL128 add: col2 + 1.25
    exprs.push_back(make_bin(sirius::function_id::add,
                             make_ref_typed(2, dec128_2),
                             make_dec128_const(125, 38, 2),
                             dec128_2));
    // 6: DECIMAL128 abs: abs(col2)
    {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(2, dec128_2));
      exprs.push_back(make_func(sirius::function_id::abs, std::move(args), dec128_2));
    }
    // 7: Cross-scale DECIMAL64 comparison: col0 (scale 2) > 50.000 (scale 3)
    exprs.push_back(make_cmp(
      sirius::comparison_type::gt, make_ref_typed(0, dec64_2), make_dec64_const(50000, 18, 3)));

    exp_executor mat_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
    auto mat_out = mat_exec.evaluate(tv);
    REQUIRE(mat_out != nullptr);
    // MATERIALIZE allocates a temporary column to restore col0 from DECIMAL32 to DECIMAL64
    CHECK(mat_exec.restored_reference_cast_count_for_testing() == 1);

    exp_executor jit_exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    auto jit_out = jit_exec.evaluate(tv);
    REQUIRE(jit_out != nullptr);
    // NVRTC_JIT restores col0 inline in registers and compiles all 8 expressions in one kernel!
    CHECK(jit_exec.restored_reference_cast_count_for_testing() == 0);

    REQUIRE(jit_out->num_columns() == mat_out->num_columns());
    for (cudf::size_type c = 0; c < jit_out->num_columns(); ++c) {
      CAPTURE(c);
      auto const jcol = jit_out->view().column(c);
      auto const mcol = mat_out->view().column(c);
      REQUIRE(jcol.type() == mcol.type());
      CHECK(jcol.null_count() == mcol.null_count());
      auto const elem_size = cudf::size_of(jcol.type());
      std::vector<std::uint8_t> jbytes(n_rows * elem_size);
      std::vector<std::uint8_t> mbytes(n_rows * elem_size);
      REQUIRE(cudaMemcpy(
                jbytes.data(), jcol.head<std::uint8_t>(), jbytes.size(), cudaMemcpyDeviceToHost) ==
              cudaSuccess);
      REQUIRE(cudaMemcpy(
                mbytes.data(), mcol.head<std::uint8_t>(), mbytes.size(), cudaMemcpyDeviceToHost) ==
              cudaSuccess);
      CHECK(jbytes == mbytes);
    }
  }

  SECTION("DECIMAL arithmetic overflow throws invalid_input_exception and TRY suppresses it")
  {
    auto const dec32_t = logical_type::make_decimal(9, 2);
    // Carrier max for DECIMAL32 (int32_t) is INT32_MAX (2,147,483,647)
    auto input = make_decimal32_batch(*space, 2, {100, std::numeric_limits<std::int32_t>::max()});
    auto input_ro = input->to_read_only();
    auto tv       = input_ro.get_data()->cast<gpu_table_representation>().get_table_view();

    std::vector<std::unique_ptr<ast_node>> add_args;
    add_args.push_back(make_ref_typed(0, dec32_t));
    add_args.push_back(make_dec32_const(1, 9, 2));
    auto add_expr = make_func(sirius::function_id::add, std::move(add_args), dec32_t);

    exp_executor exec(
      *add_expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::invalid_input_exception);

    auto try_add = make_unary(sirius::ast::unary_op::kind::op_try, std::move(add_expr));
    exp_executor try_exec(
      *try_add, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    auto try_out = try_exec.evaluate(tv);
    CHECK(try_out->view().column(0).null_count() == 1);
    CHECK(copy_valids_to_host(try_out->view().column(0)) == std::vector<bool>{true, false});
    CHECK(copy_column_to_host<std::int32_t>(try_out->view().column(0))[0] == 101);

    // 128-bit multiplication overflow on DECIMAL128 throws and TRY suppresses it!
    auto const dec128_t = logical_type::make_decimal(38, 2);
    __int128_t const max128 =
      (static_cast<__int128_t>(std::numeric_limits<std::int64_t>::max()) << 64) |
      static_cast<__int128_t>(~0ULL);
    auto input128    = make_decimal128_batch(*space, 2, {100, max128});
    auto input128_ro = input128->to_read_only();
    auto tv128       = input128_ro.get_data()->cast<gpu_table_representation>().get_table_view();

    std::vector<std::unique_ptr<ast_node>> mul128_args;
    mul128_args.push_back(make_ref_typed(0, dec128_t));
    mul128_args.push_back(make_dec128_const(2, 38, 0));
    auto mul128_expr = make_func(sirius::function_id::mul, std::move(mul128_args), dec128_t);

    exp_executor exec128(
      *mul128_expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    REQUIRE_THROWS_AS(exec128.evaluate(tv128), sirius::invalid_input_exception);

    auto try_mul128 = make_unary(sirius::ast::unary_op::kind::op_try, std::move(mul128_expr));
    exp_executor try_exec128(
      *try_mul128, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    auto try_out128 = try_exec128.evaluate(tv128);
    CHECK(try_out128->view().column(0).null_count() == 1);
    CHECK(copy_valids_to_host(try_out128->view().column(0)) == std::vector<bool>{true, false});
    CHECK(static_cast<std::int64_t>(
            copy_column_to_host<__int128_t>(try_out128->view().column(0))[0]) == 200);
  }
}

TEST_CASE("nvrtc_jit - integer arithmetic under TRY is exact up to the edges of every integer type",
          "[expression_evaluator][nvrtc_jit][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  using sirius::function_id;
  // The exact result of each operation, or nothing where DuckDB raises an error or returns NULL.
  struct exact {
    static std::optional<__int128_t> apply(function_id fid,
                                           __int128_t a,
                                           __int128_t b,
                                           __int128_t lowest)
    {
      __int128_t result = 0;
      switch (fid) {
        case function_id::add: return a + b;
        case function_id::sub: return a - b;
        case function_id::mul:
          if (__builtin_mul_overflow(a, b, &result)) { return std::nullopt; }
          return result;
        case function_id::div:
          if (b == 0) { return std::nullopt; }
          return a / b;
        case function_id::mod:
          // DuckDB raises for the lowest value modulo -1 as it does for their quotient.
          if (b == 0 || (a == lowest && b == -1)) { return std::nullopt; }
          return a % b;
        case function_id::negate: return -a;
        default: return a < 0 ? -a : a;
      }
    }
  };

  auto const check = [&]<typename T>(cudf::type_id carrier, type_id sql_type) {
    CAPTURE(cudf::type_to_name(cudf::data_type{carrier}));
    using limits            = std::numeric_limits<T>;
    __int128_t const lowest = limits::min();
    __int128_t const max    = limits::max();
    // root * root is 2^bits, and for a signed type (root / 2) * root is one past the maximum while
    // its negation is the lowest value.
    __int128_t const root = __int128_t{1} << (sizeof(T) * 4);
    std::vector<__int128_t> edges;
    for (__int128_t const e : {__int128_t{0},
                               __int128_t{1},
                               __int128_t{2},
                               __int128_t{3},
                               root / 2 - 1,
                               root / 2,
                               root / 2 + 1,
                               root - 1,
                               root,
                               root + 1,
                               max / 2,
                               max / 2 + 1,
                               max - 1,
                               max}) {
      if (e <= max) { edges.push_back(e); }
      if (limits::is_signed && e != 0) { edges.push_back(-e); }
    }
    if (limits::is_signed) { edges.push_back(lowest); }

    std::vector<T> lhs;
    std::vector<T> rhs;
    for (__int128_t const a : edges) {
      for (__int128_t const b : edges) {
        lhs.push_back(static_cast<T>(a));
        rhs.push_back(static_cast<T>(b));
      }
    }
    auto col_a = make_bulk_column<T>(cudf::data_type{carrier}, lhs, {}, stream, mr);
    auto col_b = make_bulk_column<T>(cudf::data_type{carrier}, rhs, {}, stream, mr);
    cudf::table_view const tv{{col_a->view(), col_b->view()}};

    auto const type = logical_type::make(sql_type);
    std::vector<function_id> operations{
      function_id::add, function_id::sub, function_id::mul, function_id::div, function_id::mod};
    if (limits::is_signed) {
      operations.push_back(function_id::negate);
      operations.push_back(function_id::abs);
    }
    duckdb::vector<std::unique_ptr<ast_node>> exprs;
    for (function_id const fid : operations) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, type));
      if (fid != function_id::negate && fid != function_id::abs) {
        args.push_back(make_ref_typed(1, type));
      }
      exprs.push_back(
        make_unary(sirius::ast::unary_op::kind::op_try, make_func(fid, std::move(args), type)));
    }
    exp_executor exec(
      exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    auto const out = exec.evaluate(tv);

    for (std::size_t op = 0; op < operations.size(); ++op) {
      CAPTURE(static_cast<int>(operations[op]));
      auto const column = out->view().column(static_cast<cudf::size_type>(op));
      auto const valids = copy_valids_to_host(column);
      auto const values = copy_column_to_host<T>(column);
      for (std::size_t row = 0; row < lhs.size(); ++row) {
        auto const expected = exact::apply(operations[op], lhs[row], rhs[row], lowest);
        bool const fits     = expected && *expected >= lowest && *expected <= max;
        if (valids[row] != fits || (fits && values[row] != static_cast<T>(*expected))) {
          FAIL("operation " << static_cast<int>(operations[op]) << " on row " << row << ": lhs "
                            << static_cast<long double>(lhs[row]) << ", rhs "
                            << static_cast<long double>(rhs[row]) << ", valid " << valids[row]
                            << ", expected valid " << fits);
        }
      }
    }
  };
  check.template operator()<std::int8_t>(cudf::type_id::INT8, type_id::TINYINT);
  check.template operator()<std::int16_t>(cudf::type_id::INT16, type_id::SMALLINT);
  check.template operator()<std::int32_t>(cudf::type_id::INT32, type_id::INTEGER);
  check.template operator()<std::int64_t>(cudf::type_id::INT64, type_id::BIGINT);
  check.template operator()<std::uint8_t>(cudf::type_id::UINT8, type_id::UTINYINT);
  check.template operator()<std::uint16_t>(cudf::type_id::UINT16, type_id::USMALLINT);
  check.template operator()<std::uint32_t>(cudf::type_id::UINT32, type_id::UINTEGER);
  check.template operator()<std::uint64_t>(cudf::type_id::UINT64, type_id::UBIGINT);
}

TEST_CASE("nvrtc_jit - arithmetic and casts are exact up to the limits of their types",
          "[expression_evaluator][nvrtc_jit][decimal][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  using sirius::function_id;
  using int128     = __int128_t;
  auto const nvrtc = sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT};
  auto const pow10 = [](int exponent) {
    int128 value = 1;
    for (int i = 0; i < exponent; ++i) {
      value *= 10;
    }
    return value;
  };
  // A SQL type together with the cuDF column type that carries it. `max` and `lowest` are the
  // limits of the SQL type: a DECIMAL holds fewer than 10^precision in magnitude, which is less
  // than its carrier holds, and DuckDB raises for a result outside it.
  struct carried {
    logical_type sql;
    cudf::data_type column;
    int scale;
    int precision;  // 0 for an integer type

    [[nodiscard]] int bits() const { return static_cast<int>(cudf::size_of(column)) * 8; }
    [[nodiscard]] bool is_signed() const { return !cudf::is_unsigned(column); }
    [[nodiscard]] int128 max() const
    {
      if (precision > 0) {
        int128 limit = 1;
        for (int i = 0; i < precision; ++i) {
          limit *= 10;
        }
        return limit - 1;
      }
      if (!is_signed()) { return (int128{1} << bits()) - 1; }
      return ((int128{1} << (bits() - 2)) - 1) * 2 + 1;
    }
    [[nodiscard]] int128 lowest() const
    {
      if (precision > 0) { return -max(); }
      return is_signed() ? -(int128{1} << (bits() - 2)) * 2 : 0;
    }
    [[nodiscard]] bool holds(int128 v) const { return v >= lowest() && v <= max(); }
  };
  auto const decimal = [](int precision, int scale) {
    auto const id = precision <= 9    ? cudf::type_id::DECIMAL32
                    : precision <= 18 ? cudf::type_id::DECIMAL64
                                      : cudf::type_id::DECIMAL128;
    return carried{
      logical_type::make_decimal(precision, scale), cudf::data_type{id, -scale}, scale, precision};
  };
  auto const integer = [](type_id sql, cudf::type_id column) {
    return carried{logical_type::make(sql), cudf::data_type{column}, 0, 0};
  };
  auto const upload = [&](carried const& type, std::vector<int128> const& values) {
    auto const as = [&]<typename T>() {
      std::vector<T> narrowed(values.begin(), values.end());
      return make_bulk_column<T>(type.column, narrowed, {}, stream, mr);
    };
    switch (cudf::size_of(type.column)) {
      case 1:
        return type.is_signed() ? as.template operator()<std::int8_t>()
                                : as.template operator()<std::uint8_t>();
      case 2:
        return type.is_signed() ? as.template operator()<std::int16_t>()
                                : as.template operator()<std::uint16_t>();
      case 4:
        return type.is_signed() ? as.template operator()<std::int32_t>()
                                : as.template operator()<std::uint32_t>();
      case 8:
        return type.is_signed() ? as.template operator()<std::int64_t>()
                                : as.template operator()<std::uint64_t>();
      default: return as.template operator()<int128>();
    }
  };
  auto const download = [](cudf::column_view const& column) {
    auto const as = [&]<typename T>() {
      auto const host = copy_column_to_host<T>(column);
      return std::vector<int128>(host.begin(), host.end());
    };
    switch (cudf::size_of(column.type())) {
      case 2: return as.template operator()<std::int16_t>();
      case 4: return as.template operator()<std::int32_t>();
      case 8: return as.template operator()<std::int64_t>();
      default: return as.template operator()<int128>();
    }
  };
  // Evaluates @p expr, which is NULL exactly where the operation under test fails, and compares
  // every row with @p expected.
  auto const check = [&](std::unique_ptr<ast_node> expr,
                         cudf::table_view const& tv,
                         std::vector<std::optional<int128>> const& expected) {
    std::array<sirius::ast::node const*, 1> const in = {expr.get()};
    auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
    REQUIRE(plan.has_value());
    REQUIRE(plan->is_direct());
    exp_executor exec(*expr, mr, stream, nvrtc);
    auto const out    = exec.evaluate(tv);
    auto const valids = copy_valids_to_host(out->view().column(0));
    auto const values = download(out->view().column(0));
    for (std::size_t row = 0; row < expected.size(); ++row) {
      if (valids[row] != expected[row].has_value() ||
          (expected[row] && values[row] != *expected[row])) {
        FAIL("row " << row << ": valid " << valids[row] << ", expected valid "
                    << expected[row].has_value());
      }
    }
  };
  // Values at both ends of @p type, around the square root of its range, and around @p bound.
  auto const edges = [](carried const& type, int128 bound = 0) {
    int128 const root = int128{1} << (type.bits() / 2);
    std::vector<int128> values;
    for (int128 const e : {int128{0},
                           int128{1},
                           int128{2},
                           int128{3},
                           root / 2 - 1,
                           root / 2,
                           root / 2 + 1,
                           root - 1,
                           root,
                           root + 1,
                           type.max() / 2,
                           type.max() / 2 + 1,
                           type.max() - 1,
                           type.max(),
                           bound - 1,
                           bound,
                           bound + 1}) {
      if (e < 0) { continue; }
      if (type.holds(e)) { values.push_back(e); }
      if (e != 0 && type.holds(-e)) { values.push_back(-e); }
    }
    values.push_back(type.lowest());
    return values;
  };

  SECTION("addition, subtraction and multiplication")
  {
    struct shape {
      function_id operation;
      carried lhs;
      carried rhs;
      carried result;
    };
    std::vector<shape> shapes;
    for (function_id const operation : {function_id::add, function_id::sub}) {
      shapes.push_back({operation, decimal(9, 2), decimal(9, 2), decimal(9, 2)});
      shapes.push_back({operation, decimal(9, 2), decimal(9, 2), decimal(18, 2)});
      shapes.push_back({operation, decimal(18, 2), decimal(18, 2), decimal(18, 2)});
      shapes.push_back({operation, decimal(9, 0), decimal(18, 2), decimal(18, 2)});
      shapes.push_back({operation, decimal(18, 2), decimal(18, 4), decimal(18, 4)});
      shapes.push_back({operation, decimal(38, 2), decimal(38, 2), decimal(38, 2)});
      shapes.push_back({operation, decimal(18, 2), decimal(38, 2), decimal(38, 2)});
      shapes.push_back({operation, decimal(38, 2), decimal(38, 4), decimal(38, 4)});
      shapes.push_back({operation, decimal(38, 0), decimal(18, 2), decimal(38, 2)});
      // An operand wider than the result.
      shapes.push_back({operation, decimal(18, 2), decimal(9, 2), decimal(9, 2)});
      shapes.push_back({operation, decimal(18, 2), decimal(38, 2), decimal(18, 2)});
    }
    shapes.push_back({function_id::mul, decimal(9, 0), decimal(9, 0), decimal(18, 0)});
    shapes.push_back({function_id::mul, decimal(18, 0), decimal(18, 0), decimal(18, 0)});
    shapes.push_back({function_id::mul, decimal(18, 0), decimal(18, 0), decimal(38, 0)});
    shapes.push_back({function_id::mul, decimal(38, 0), decimal(18, 0), decimal(38, 0)});
    shapes.push_back({function_id::mul, decimal(18, 0), decimal(38, 0), decimal(38, 0)});
    shapes.push_back({function_id::mul, decimal(38, 0), decimal(9, 0), decimal(38, 0)});
    shapes.push_back({function_id::mul, decimal(38, 0), decimal(38, 0), decimal(38, 0)});

    for (std::size_t index = 0; index < shapes.size(); ++index) {
      auto const& [operation, lhs, rhs, result] = shapes[index];
      CAPTURE(index);
      std::vector<int128> left;
      std::vector<int128> right;
      std::vector<std::optional<int128>> expected;
      int const common     = std::max(lhs.scale, rhs.scale);
      int128 const f_left  = pow10(common - lhs.scale);
      int128 const f_right = pow10(common - rhs.scale);
      for (int128 const a : edges(lhs)) {
        for (int128 const b : edges(rhs)) {
          left.push_back(a);
          right.push_back(b);
          int128 exact  = 0;
          bool overflow = false;
          if (operation == function_id::mul) {
            overflow = __builtin_mul_overflow(a, b, &exact);
          } else {
            int128 scaled_a = 0;
            int128 scaled_b = 0;
            overflow =
              __builtin_mul_overflow(a, f_left, &scaled_a) ||
              __builtin_mul_overflow(b, f_right, &scaled_b) ||
              (operation == function_id::add ? __builtin_add_overflow(scaled_a, scaled_b, &exact)
                                             : __builtin_sub_overflow(scaled_a, scaled_b, &exact));
          }
          expected.push_back(!overflow && result.holds(exact) ? std::optional{exact}
                                                              : std::nullopt);
        }
      }
      auto col_l = upload(lhs, left);
      auto col_r = upload(rhs, right);
      cudf::table_view const tv{{col_l->view(), col_r->view()}};
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, lhs.sql));
      args.push_back(make_ref_typed(1, rhs.sql));
      check(make_unary(sirius::ast::unary_op::kind::op_try,
                       make_func(operation, std::move(args), result.sql)),
            tv,
            expected);
    }
  }

  SECTION("a cast to a DECIMAL fails exactly from its limit on")
  {
    struct shape {
      carried source;
      carried target;
      int precision;
    };
    std::vector<shape> const shapes{
      {decimal(9, 2), decimal(9, 4), 9},
      {decimal(9, 0), decimal(18, 9), 18},
      {decimal(9, 2), decimal(18, 2), 18},
      {decimal(18, 2), decimal(9, 2), 9},
      {decimal(18, 0), decimal(38, 20), 38},
      {decimal(38, 0), decimal(38, 37), 38},
      {decimal(38, 1), decimal(38, 2), 38},
      {decimal(38, 2), decimal(18, 4), 18},
      {integer(type_id::TINYINT, cudf::type_id::INT8), decimal(9, 7), 9},
      {integer(type_id::SMALLINT, cudf::type_id::INT16), decimal(9, 5), 9},
      {integer(type_id::INTEGER, cudf::type_id::INT32), decimal(9, 2), 9},
      {integer(type_id::INTEGER, cudf::type_id::INT32), decimal(18, 9), 18},
      {integer(type_id::BIGINT, cudf::type_id::INT64), decimal(18, 0), 18},
      {integer(type_id::BIGINT, cudf::type_id::INT64), decimal(38, 20), 38},
      {integer(type_id::BIGINT, cudf::type_id::INT64), decimal(9, 0), 9},
      {integer(type_id::UINTEGER, cudf::type_id::UINT32), decimal(9, 0), 9},
      {integer(type_id::UBIGINT, cudf::type_id::UINT64), decimal(38, 19), 38}};
    for (std::size_t index = 0; index < shapes.size(); ++index) {
      auto const& [source, target, precision] = shapes[index];
      CAPTURE(index);
      // The cast multiplies by `factor` and fails from the first source value whose product has
      // more than `precision` digits.
      int128 const factor = pow10(target.scale - source.scale);
      int128 const bound  = pow10(precision) / factor;
      auto const values   = edges(source, bound);
      std::vector<std::optional<int128>> expected;
      for (int128 const v : values) {
        expected.push_back(v > -bound && v < bound ? std::optional{v * factor} : std::nullopt);
      }
      auto col = upload(source, values);
      cudf::table_view const tv{{col->view()}};
      check(make_cast(make_ref_typed(0, source.sql), target.sql, /*try_cast=*/true), tv, expected);
    }
  }

  // The sections below run operations whose operands cannot make them overflow, at both ends of
  // those operands, next to the nearest operation that can, at the first value that overflows.
  auto const int32  = integer(type_id::INTEGER, cudf::type_id::INT32);
  auto const bigint = integer(type_id::BIGINT, cudf::type_id::INT64);
  auto const hugeint =
    carried{logical_type::make(type_id::HUGEINT), cudf::data_type{cudf::type_id::DECIMAL128}, 0, 0};
  auto const try_of = [](std::unique_ptr<ast_node> expr) {
    return make_unary(sirius::ast::unary_op::kind::op_try, std::move(expr));
  };
  auto const binary = [](function_id operation,
                         std::unique_ptr<ast_node> l,
                         std::unique_ptr<ast_node> r,
                         logical_type const& result) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(std::move(l));
    args.push_back(std::move(r));
    return make_func(operation, std::move(args), result);
  };
  auto const widened = [&](std::uint32_t column) {
    return make_cast(make_ref_typed(column, int32.sql), bigint.sql, /*try_cast=*/false);
  };
  auto const in_type = [](carried const& type, int128 exact) {
    return type.holds(exact) ? std::optional{exact} : std::nullopt;
  };

  SECTION("integers widened by a cast multiply exactly")
  {
    std::vector<int128> left;
    std::vector<int128> right;
    std::vector<std::optional<int128>> expected;
    for (int128 const a : edges(int32)) {
      for (int128 const b : edges(int32)) {
        left.push_back(a);
        right.push_back(b);
        expected.emplace_back(a * b);
      }
    }
    auto col_l = upload(int32, left);
    auto col_r = upload(int32, right);
    cudf::table_view const tv{{col_l->view(), col_r->view()}};
    check(try_of(binary(function_id::mul, widened(0), widened(1), bigint.sql)), tv, expected);
  }

  SECTION("division and modulo by a literal")
  {
    auto const values = edges(int32);
    auto col          = upload(int32, values);
    cudf::table_view const tv{{col->view()}};
    for (std::int32_t const divisor : {3, -3, 7, 1, -1}) {
      CAPTURE(divisor);
      for (function_id const operation : {function_id::int_div, function_id::mod}) {
        std::vector<std::optional<int128>> expected;
        for (int128 const v : values) {
          // The lowest value by -1 raises for the quotient and for the remainder.
          if (v == int32.lowest() && divisor == -1) {
            expected.emplace_back(std::nullopt);
          } else {
            expected.emplace_back(operation == function_id::mod ? v % divisor : v / divisor);
          }
        }
        check(try_of(binary(
                operation, make_ref_typed(0, int32.sql), make_int_const(divisor), int32.sql)),
              tv,
              expected);
      }
    }
  }

  SECTION("a BIGINT column carried in 16 bits")
  {
    auto const carrier = carried{bigint.sql, cudf::data_type{cudf::type_id::INT16}, 0, 0};
    auto const values  = edges(carrier);
    auto col           = upload(carrier, values);
    cudf::table_view const tv{{col->view()}};
    auto const column = [&] { return make_ref_typed(0, bigint.sql); };
    auto const run = [&](std::unique_ptr<ast_node> expr, auto const& exact, carried const& type) {
      std::vector<std::optional<int128>> expected;
      for (int128 const v : values) {
        expected.push_back(in_type(type, exact(v)));
      }
      check(try_of(std::move(expr)), tv, expected);
    };
    auto const smallint = integer(type_id::SMALLINT, cudf::type_id::INT16);
    run(
      binary(function_id::mul, column(), column(), bigint.sql),
      [](int128 v) { return v * v; },
      bigint);
    {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(column());
      run(
        make_func(function_id::abs, std::move(args), bigint.sql),
        [](int128 v) { return v < 0 ? -v : v; },
        bigint);
    }
    {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(column());
      run(
        make_func(function_id::negate, std::move(args), bigint.sql),
        [](int128 v) { return -v; },
        bigint);
    }
    run(make_cast(column(), int32.sql, false), [](int128 v) { return v; }, int32);
    run(make_cast(column(), smallint.sql, false), [](int128 v) { return v; }, smallint);
    // One more than the largest 16-bit value does not fit SMALLINT: this addition keeps its check.
    run(
      make_cast(
        binary(function_id::add, column(), make_bigint_const(1), bigint.sql), smallint.sql, false),
      [](int128 v) { return v + 1; },
      smallint);
  }

  SECTION("a DECIMAL difference and its product are exact up to the precision of their types")
  {
    auto const price    = decimal(15, 2);
    auto const factor   = decimal(16, 2);
    auto const revenue  = decimal(18, 4);
    auto const one      = [&] { return make_dec64_const(100, 16, 2); };
    auto const discount = [&](std::uint32_t column) {
      return binary(function_id::sub, one(), make_ref_typed(column, price.sql), factor.sql);
    };
    std::vector<int128> prices;
    std::vector<int128> discounts;
    for (int128 const a : edges(price, pow10(9))) {
      for (int128 const b : edges(price, 100 - pow10(9))) {
        prices.push_back(a);
        discounts.push_back(b);
      }
    }
    // 999999999 * 1000000001 is the largest 18-digit value; 10^9 * 10^9 has 19 digits and fits
    // the 64-bit carrier.
    prices.push_back(999999999);
    discounts.push_back(100 - 1000000001);
    auto col_p = upload(price, prices);
    auto col_d = upload(price, discounts);
    cudf::table_view const tv{{col_p->view(), col_d->view()}};

    std::vector<std::optional<int128>> differences;
    std::vector<std::optional<int128>> products;
    for (std::size_t row = 0; row < prices.size(); ++row) {
      differences.emplace_back(100 - discounts[row]);
      int128 exact        = 0;
      bool const overflow = __builtin_mul_overflow(prices[row], 100 - discounts[row], &exact);
      products.push_back(overflow ? std::nullopt : in_type(revenue, exact));
    }
    REQUIRE(products.back() == std::optional{pow10(18) - 1});
    check(try_of(discount(1)), tv, differences);
    check(try_of(binary(function_id::mul, make_ref_typed(0, price.sql), discount(1), revenue.sql)),
          tv,
          products);
  }

  SECTION("a product by a literal overflows from the first literal that leaves the precision")
  {
    auto const dec14_0 = decimal(14, 0);
    auto const dec18_3 = decimal(18, 3);
    auto const values  = edges(int32);
    auto col           = upload(int32, values);
    cudf::table_view const tv{{col->view()}};
    // 2^31 * 465661287 is the last product of 18 digits, so the next literal overflows.
    for (std::int64_t const literal : {1000LL, 465661287LL, 465661288LL, 99999999999999LL}) {
      CAPTURE(literal);
      std::vector<std::optional<int128>> expected;
      for (int128 const v : values) {
        expected.push_back(in_type(dec18_3, v * literal));
      }
      check(try_of(binary(function_id::mul,
                          make_cast(make_ref_typed(0, int32.sql), dec14_0.sql, false),
                          make_dec64_const(literal, 14, 3),
                          dec18_3.sql)),
            tv,
            expected);
    }
  }

  SECTION("a product over COALESCE or CASE overflows by the values of every arm")
  {
    auto const values = edges(int32);
    std::vector<std::int32_t> payloads(values.begin(), values.end());
    std::vector<bool> valids(values.size(), true);
    // NULL rows keep an extreme payload under the cleared validity bit.
    for (std::size_t row = 0; row < valids.size(); row += 3) {
      valids[row] = false;
    }
    auto col_n = make_bulk_column<std::int32_t>(int32.column, payloads, valids, stream, mr);
    auto col_v = upload(int32, values);
    cudf::table_view const tv{{col_n->view(), col_v->view()}};
    // 2^31 * 2^32 is the lowest BIGINT, so that product never overflows; with 2^33 every value
    // from 2^30 on does, whichever arm it comes from.
    for (std::int64_t const multiplier : {std::int64_t{1} << 32, std::int64_t{1} << 33}) {
      CAPTURE(multiplier);
      std::vector<std::optional<int128>> coalesced;
      std::vector<std::optional<int128>> selected;
      for (std::size_t row = 0; row < values.size(); ++row) {
        coalesced.push_back(in_type(bigint, (valids[row] ? values[row] : 7) * multiplier));
        // CASE WHEN c1 > 0 THEN c1 ELSE c0 END is NULL where it selects a NULL c0.
        bool const takes_first = values[row] > 0;
        selected.push_back(takes_first || valids[row] ? in_type(bigint, values[row] * multiplier)
                                                      : std::nullopt);
      }
      std::vector<std::unique_ptr<ast_node>> children;
      children.push_back(widened(0));
      children.push_back(make_bigint_const(7));
      check(try_of(binary(function_id::mul,
                          make_coalesce(std::move(children), bigint.sql),
                          make_bigint_const(multiplier),
                          bigint.sql)),
            tv,
            coalesced);

      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(
        {make_cmp(sirius::comparison_type::gt, make_ref_typed(1, int32.sql), make_int_const(0)),
         widened(1)});
      check(try_of(binary(function_id::mul,
                          std::make_unique<ast_node>(
                            sirius::ast::case_expr{std::move(cases), widened(0), bigint.sql}),
                          make_bigint_const(multiplier),
                          bigint.sql)),
            tv,
            selected);
    }
  }

  SECTION("an operation that cannot overflow passes on the Overflow Poison of its operand")
  {
    // abs overflows for the lowest INTEGER; the cast and the product after it cannot.
    std::vector<int128> const values{0, -5, int32.lowest(), int32.max()};
    auto col = upload(int32, values);
    cudf::table_view const tv{{col->view()}};
    auto const expr = [&] {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, int32.sql));
      return binary(
        function_id::mul,
        make_cast(make_func(function_id::abs, std::move(args), int32.sql), bigint.sql, false),
        make_bigint_const(2),
        bigint.sql);
    };
    check(try_of(expr()), tv, {0, 10, std::nullopt, 2 * int32.max()});
    auto const unguarded = expr();
    exp_executor exec(*unguarded, mr, stream, nvrtc);
    REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::invalid_input_exception);
  }

  SECTION("a column that holds more digits than its DECIMAL type overflows like any value")
  {
    // Nothing holds a column to its precision: this evaluator's DECIMAL division and the
    // materialize path pass on what the carrier holds. The second row has 19 digits.
    auto const dec18_2 = decimal(18, 2);
    auto col           = upload(dec18_2, {100, 1'999'999'999'999'999'998});
    cudf::table_view const tv{{col->view()}};
    auto const times_500 = [&] {
      return binary(function_id::mul,
                    make_cast(make_ref_typed(0, dec18_2.sql), bigint.sql, false),
                    make_bigint_const(500),
                    bigint.sql);
    };
    // 20000000000000000 * 500 does not fit a BIGINT.
    check(try_of(times_500()), tv, {500, std::nullopt});
    auto const unguarded = times_500();
    exp_executor exec(*unguarded, mr, stream, nvrtc);
    REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::invalid_input_exception);

    // DuckDB negates the storage integer and does not look at the precision.
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, dec18_2.sql));
    check(try_of(make_func(function_id::negate, std::move(args), dec18_2.sql)),
          tv,
          {-100, -1'999'999'999'999'999'998});
  }

  SECTION("a negation or absolute value passes on more digits than its type has")
  {
    auto const unary =
      [](function_id operation, std::unique_ptr<ast_node> operand, logical_type const& result) {
        std::vector<std::unique_ptr<ast_node>> args;
        args.push_back(std::move(operand));
        return make_func(operation, std::move(args), result);
      };
    for (function_id const operation : {function_id::negate, function_id::abs}) {
      CAPTURE(static_cast<int>(operation));
      int128 const sign = operation == function_id::negate ? -1 : 1;
      {
        // 1.5 * 10^38 is a HUGEINT and has one digit too many for a DECIMAL(38,0).
        auto col = upload(hugeint, {5, 15 * pow10(37), -15 * pow10(37)});
        cudf::table_view const tv{{col->view()}};
        check(make_cast(unary(operation, make_ref_typed(0, hugeint.sql), hugeint.sql),
                        logical_type::make_decimal(38, 0),
                        /*try_cast=*/true),
              tv,
              {sign * 5, std::nullopt, std::nullopt});
      }
      {
        // 9999999999999999.99 / 0.50 has 19 digits in a DECIMAL(18,2), which the division does
        // not check, and its integer part times 500 does not fit a BIGINT.
        auto const dec18_2 = decimal(18, 2);
        auto col           = upload(dec18_2, {100, dec18_2.max()});
        cudf::table_view const tv{{col->view()}};
        auto quotient = binary(function_id::div,
                               make_ref_typed(0, dec18_2.sql),
                               make_dec64_const(50, 18, 2),
                               dec18_2.sql);
        check(try_of(binary(
                function_id::mul,
                make_cast(unary(operation, std::move(quotient), dec18_2.sql), bigint.sql, false),
                make_bigint_const(500),
                bigint.sql)),
              tv,
              {sign * 1000, std::nullopt});
      }
    }
  }

  SECTION("HUGEINT arithmetic raises exactly where DuckDB does")
  {
    int128 const max    = hugeint.max();
    int128 const lowest = hugeint.lowest();
    int128 const pow126 = int128{1} << 126;
    int128 const pow64  = int128{1} << 64;
    int128 const pow63  = int128{1} << 63;
    std::vector<std::array<int128, 2>> const rows{{6 * pow10(37), 6 * pow10(37)},
                                                  {pow10(19), pow10(19)},
                                                  {3 * pow10(19), 3 * pow10(19)},
                                                  {max, 0},
                                                  {max, 1},
                                                  {max, -1},
                                                  {-max, 1},
                                                  {-max, -1},
                                                  {lowest, 0},
                                                  {0, lowest},
                                                  {lowest, 1},
                                                  {1, lowest},
                                                  {lowest, -1},
                                                  {-1, lowest},
                                                  {lowest, 2},
                                                  {lowest, lowest},
                                                  {pow126, 2},
                                                  {pow126 - 1, 2},
                                                  {-pow126, 2},
                                                  {2, -pow126},
                                                  {-pow126, -2},
                                                  {pow63, pow64},
                                                  {-pow63, pow64},
                                                  {pow64, pow64},
                                                  {pow64 - 1, pow63},
                                                  {-(pow64 - 1), pow63}};
    std::vector<int128> left;
    std::vector<int128> right;
    for (auto const& row : rows) {
      left.push_back(row[0]);
      right.push_back(row[1]);
    }
    auto col_l = upload(hugeint, left);
    auto col_r = upload(hugeint, right);
    cudf::table_view const tv{{col_l->view(), col_r->view()}};
    // DuckDB returns every sum and difference its 128 bits hold (`Hugeint::TryAddInPlace`,
    // `Hugeint::TrySubtractInPlace`). It multiplies magnitudes (`Hugeint::TryMultiply`), so the
    // lowest value, of magnitude 2^127, is a product only of itself by 1.
    auto const duckdb_returns = [&](function_id operation, int128 l, int128 r) {
      int128 exact = 0;
      if (operation == function_id::add) {
        return __builtin_add_overflow(l, r, &exact) ? std::nullopt : std::optional{exact};
      }
      if (operation == function_id::sub) {
        return __builtin_sub_overflow(l, r, &exact) ? std::nullopt : std::optional{exact};
      }
      bool const overflow = __builtin_mul_overflow(l, r, &exact);
      return overflow || (exact == lowest && l != lowest && r != lowest) ? std::nullopt
                                                                         : std::optional{exact};
    };
    for (function_id const operation : {function_id::add, function_id::sub, function_id::mul}) {
      CAPTURE(static_cast<int>(operation));
      std::vector<std::optional<int128>> expected;
      for (auto const& row : rows) {
        expected.push_back(duckdb_returns(operation, row[0], row[1]));
      }
      check(
        try_of(binary(
          operation, make_ref_typed(0, hugeint.sql), make_ref_typed(1, hugeint.sql), hugeint.sql)),
        tv,
        expected);
    }
    // More than 38 digits, and the lowest value as a sum, a difference and a product.
    REQUIRE(duckdb_returns(function_id::add, rows[0][0], rows[0][1]) == 12 * pow10(37));
    REQUIRE(duckdb_returns(function_id::mul, rows[1][0], rows[1][1]) == pow10(38));
    REQUIRE(duckdb_returns(function_id::add, -max, -1) == lowest);
    REQUIRE(duckdb_returns(function_id::sub, -max, 1) == lowest);
    REQUIRE(duckdb_returns(function_id::mul, lowest, 1) == lowest);
    REQUIRE_FALSE(duckdb_returns(function_id::mul, -pow126, 2).has_value());
  }

  SECTION("a cast between HUGEINT and an integer, a BOOLEAN or a DECIMAL is an integer cast")
  {
    struct conversion {
      carried source;
      carried target;
      std::vector<int128> values;
      std::vector<std::optional<int128>> expected;
    };
    int128 const pow63 = int128{1} << 63;
    std::vector<conversion> const conversions{
      // A DECIMAL(38,0) keeps all of its 38 digits; an integer and a BOOLEAN widen.
      {decimal(38, 0), hugeint, {pow10(38) - 1, 1 - pow10(38)}, {pow10(38) - 1, 1 - pow10(38)}},
      {bigint, hugeint, {-pow63, -1, 7}, {-pow63, -1, 7}},
      {integer(type_id::UBIGINT, cudf::type_id::UINT64), hugeint, {2 * pow63 - 1}, {2 * pow63 - 1}},
      {integer(type_id::BOOLEAN, cudf::type_id::BOOL8), hugeint, {1, 0}, {1, 0}},
      // HUGEINT -> BIGINT fails outside 64 bits.
      {hugeint,
       bigint,
       {pow63 - 1, pow63, -pow63, -pow63 - 1, hugeint.max()},
       {pow63 - 1, std::nullopt, -pow63, std::nullopt, std::nullopt}},
      // HUGEINT -> DECIMAL fails from 10^(precision - scale) on.
      {hugeint,
       decimal(38, 0),
       {pow10(38) - 1, pow10(38), -pow10(38), 1 - pow10(38)},
       {pow10(38) - 1, std::nullopt, std::nullopt, 1 - pow10(38)}},
      {hugeint,
       decimal(18, 2),
       {pow10(16) - 1, pow10(16), -7},
       {pow10(18) - 100, std::nullopt, -700}}};
    for (std::size_t index = 0; index < conversions.size(); ++index) {
      auto const& [source, target, values, expected] = conversions[index];
      CAPTURE(index);
      auto col = upload(source, values);
      cudf::table_view const tv{{col->view()}};
      check(make_cast(make_ref_typed(0, source.sql), target.sql, /*try_cast=*/true), tv, expected);
    }
  }

  SECTION("without TRY the first value past a limit raises and the last one inside returns")
  {
    auto const raises_only_past = [&](std::unique_ptr<ast_node> expr,
                                      carried const& type,
                                      std::array<int128, 2> inside,
                                      std::array<int128, 2> outside) {
      exp_executor exec(*expr, mr, stream, nvrtc);
      // The first row is 1 and 1, which raise under no operation, a modulo included.
      auto const evaluate = [&](std::array<int128, 2> row) {
        auto col_l = upload(type, {1, row[0]});
        auto col_r = upload(type, {1, row[1]});
        return exec.evaluate(cudf::table_view{{col_l->view(), col_r->view()}});
      };
      CHECK_NOTHROW(evaluate(inside));
      CHECK_THROWS_AS(evaluate(outside), sirius::invalid_input_exception);
    };
    auto const columns = [&](function_id operation, carried const& type, carried const& result) {
      return binary(
        operation, make_ref_typed(0, type.sql), make_ref_typed(1, type.sql), result.sql);
    };
    // A difference of 10^38 fits the 128-bit carrier and not the 38 digits.
    auto const dec38 = decimal(38, 2);
    raises_only_past(
      columns(function_id::sub, dec38, dec38), dec38, {dec38.max(), 0}, {dec38.max(), -1});
    raises_only_past(
      columns(function_id::add, dec38, dec38), dec38, {dec38.lowest(), 0}, {dec38.lowest(), -1});
    auto const dec18 = decimal(18, 0);
    raises_only_past(columns(function_id::add, dec18, dec18),
                     dec18,
                     {5 * pow10(17), 5 * pow10(17) - 1},
                     {5 * pow10(17), 5 * pow10(17)});
    raises_only_past(columns(function_id::mul, dec18, dec18),
                     dec18,
                     {999999999, 1000000001},
                     {pow10(9), pow10(9)});
    raises_only_past(
      columns(function_id::mod, int32, int32), int32, {int32.lowest(), 1}, {int32.lowest(), -1});
    raises_only_past(columns(function_id::mod, bigint, bigint),
                     bigint,
                     {bigint.lowest(), 1},
                     {bigint.lowest(), -1});
    raises_only_past(columns(function_id::mod, hugeint, hugeint),
                     hugeint,
                     {hugeint.lowest(), 1},
                     {hugeint.lowest(), -1});
    raises_only_past(columns(function_id::mod, hugeint, hugeint),
                     hugeint,
                     {hugeint.lowest() + 1, -1},
                     {hugeint.lowest(), -1});
    // A HUGEINT sum and difference raise only past the 128-bit carrier, far beyond 38 digits.
    raises_only_past(
      columns(function_id::add, hugeint, hugeint), hugeint, {hugeint.max(), 0}, {hugeint.max(), 1});
    raises_only_past(columns(function_id::add, hugeint, hugeint),
                     hugeint,
                     {-hugeint.max(), -1},
                     {hugeint.lowest(), -1});
    raises_only_past(columns(function_id::sub, hugeint, hugeint),
                     hugeint,
                     {-hugeint.max(), 1},
                     {hugeint.lowest(), 1});
    raises_only_past(columns(function_id::sub, hugeint, hugeint),
                     hugeint,
                     {hugeint.max(), 0},
                     {hugeint.max(), -1});
    // A HUGEINT product raises from a magnitude of 2^127 on, unless an operand has it.
    int128 const pow126 = int128{1} << 126;
    raises_only_past(
      columns(function_id::mul, hugeint, hugeint), hugeint, {pow126 - 1, 2}, {pow126, 2});
    raises_only_past(
      columns(function_id::mul, hugeint, hugeint), hugeint, {hugeint.lowest(), 1}, {-pow126, 2});
    raises_only_past(
      columns(function_id::mul, hugeint, hugeint), hugeint, {-hugeint.max(), 1}, {-pow126, 2});
  }
}

TEST_CASE("nvrtc_jit - a zero divisor raises on the rows where the division is evaluated",
          "[expression_evaluator][nvrtc_jit][sql_errors]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  using sirius::function_id;
  using sirius::ast::unary_op;
  auto const nvrtc = sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT};
  enum column : std::uint32_t { dividend, divisor, zero, dividend_null_at_zero };

  // `dividend` by `divisor` is 20 by 4, 20 by 0, NULL by 0, 20 by NULL (a NULL is loaded with the
  // payload 0) and 15 by 2. `dividend_null_at_zero` is also NULL in the second row, which leaves no
  // zero divisor on a row whose operands are both valid. `zero` holds no NULL.
  auto const run = [&]<typename T>(
                     char const* type_name, logical_type const& sql, cudf::data_type carrier) {
    std::vector<T> const dividends{T(20), T(20), T(99), T(20), T(15)};
    std::vector<T> const divisors{T(4), T(0), T(0), T(0), T(2)};
    std::vector<T> const zeros(dividends.size(), T(0));
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.push_back(
      make_bulk_column<T>(carrier, dividends, {true, true, false, true, true}, stream, mr));
    columns.push_back(
      make_bulk_column<T>(carrier, divisors, {true, true, true, false, true}, stream, mr));
    columns.push_back(make_bulk_column<T>(carrier, zeros, {}, stream, mr));
    columns.push_back(
      make_bulk_column<T>(carrier, dividends, {true, false, false, true, true}, stream, mr));
    std::vector<cudf::column_view> views;
    for (auto const& col : columns) {
      views.push_back(col->view());
    }
    cudf::table_view const tv{views};

    auto const ref    = [&](column c) { return make_ref_typed(c, sql); };
    auto const divide = [&](function_id operation, column left, column right) {
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(ref(left));
      args.push_back(ref(right));
      return make_func(operation, std::move(args), sql);
    };
    auto const project = [&](std::unique_ptr<ast_node> const& expr) {
      std::array<sirius::ast::node const*, 1> const in = {expr.get()};
      auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
      REQUIRE(plan.has_value());
      REQUIRE(plan->is_direct());
      exp_executor exec(*expr, mr, stream, nvrtc);
      return exec.evaluate(tv);
    };
    auto const raises_division_by_zero = [&](auto const& evaluate) {
      REQUIRE_THROWS_AS(evaluate(), sirius::invalid_input_exception);
      REQUIRE_THROWS_WITH(evaluate(), Catch::Matchers::ContainsSubstring("division by zero"));
    };

    bool const floating = cudf::is_floating_point(carrier);
    for (function_id const operation : {function_id::div, function_id::int_div, function_id::mod}) {
      CAPTURE(type_name, sirius::to_duckdb_function_name(operation));
      // DuckDB raises for `//` in every type, and for `/` and `%` in every type but DOUBLE and
      // FLOAT, where they follow IEEE 754.
      bool const raises = operation == function_id::int_div || !floating;
      T const first     = operation == function_id::mod ? T(0) : T(5);
      T const last      = operation == function_id::mod ? T(1) : floating ? T(7.5) : T(7);
      auto const check  = [&](std::unique_ptr<cudf::table> const& out,
                             std::vector<bool> const& valid) {
        auto const col = out->view().column(0);
        CHECK(copy_valids_to_host(col) == valid);
        auto const values = copy_column_to_host<T>(col);
        CHECK(values.front() == first);
        CHECK(values.back() == last);
        return values;
      };

      // A zero divisor decides nothing on a row where an operand is NULL.
      check(project(divide(operation, dividend_null_at_zero, divisor)),
            {true, false, false, false, true});

      if (raises) {
        raises_division_by_zero([&] {
          auto const expr = divide(operation, dividend, divisor);
          exp_executor exec(*expr, mr, stream, nvrtc);
          return exec.evaluate(tv);
        });
      } else {
        auto const values =
          check(project(divide(operation, dividend, divisor)), {true, true, false, false, true});
        CHECK((operation == function_id::div ? std::isinf(static_cast<double>(values[1]))
                                             : std::isnan(static_cast<double>(values[1]))));
      }

      // TRY turns the raising row, and no other, into NULL.
      check(project(make_unary(unary_op::kind::op_try, divide(operation, dividend, divisor))),
            {true, !raises, false, false, true});

      if (!raises) { continue; }

      // DuckDB runs the later operand of a filter's AND only where the earlier one is TRUE, and a
      // CASE branch only on the rows that select it, so a guard on the divisor keeps the division
      // from the rows where it would raise. The same operands in the other order raise.
      auto const divisor_is_not_zero = [&] {
        return make_cmp(sirius::comparison_type::not_equal, ref(divisor), ref(zero));
      };
      auto const quotient_is_not_null = [&] {
        return make_unary(unary_op::kind::op_is_not_null, divide(operation, dividend, divisor));
      };
      {
        std::vector<std::unique_ptr<ast_node>> operands;
        operands.push_back(divisor_is_not_zero());
        operands.push_back(quotient_is_not_null());
        auto const guarded = make_conj(sirius::ast::conjunction::kind::op_and, std::move(operands));
        exp_executor exec(*guarded, mr, stream, nvrtc);
        std::unique_ptr<cudf::table> kept;
        REQUIRE_NOTHROW(kept = exec.select(tv));
        CHECK(kept->num_rows() == 2);
      }
      raises_division_by_zero([&] {
        std::vector<std::unique_ptr<ast_node>> operands;
        operands.push_back(quotient_is_not_null());
        operands.push_back(divisor_is_not_zero());
        auto const unguarded =
          make_conj(sirius::ast::conjunction::kind::op_and, std::move(operands));
        exp_executor exec(*unguarded, mr, stream, nvrtc);
        return exec.select(tv);
      });
      {
        std::vector<sirius::ast::case_expr::when_then> cases;
        cases.push_back(sirius::ast::case_expr::when_then{divisor_is_not_zero(),
                                                          divide(operation, dividend, divisor)});
        std::unique_ptr<ast_node> const guarded =
          std::make_unique<ast_node>(sirius::ast::case_expr{std::move(cases), ref(zero), sql});
        auto const values = check(project(guarded), {true, true, true, true, true});
        CHECK(values[1] == T(0));
        CHECK(values[2] == T(0));
        CHECK(values[3] == T(0));
      }
    }
  };

  run.template operator()<std::int32_t>(
    "INTEGER", logical_type::make(type_id::INTEGER), cudf::data_type{cudf::type_id::INT32});
  run.template operator()<std::uint64_t>(
    "UBIGINT", logical_type::make(type_id::UBIGINT), cudf::data_type{cudf::type_id::UINT64});
  run.template operator()<std::int64_t>("DECIMAL(18,0)",
                                        logical_type::make_decimal(18, 0),
                                        cudf::data_type{cudf::type_id::DECIMAL64, 0});
  run.template operator()<__int128_t>("DECIMAL(38,0)",
                                      logical_type::make_decimal(38, 0),
                                      cudf::data_type{cudf::type_id::DECIMAL128, 0});
  run.template operator()<double>(
    "DOUBLE", logical_type::make(type_id::DOUBLE), cudf::data_type{cudf::type_id::FLOAT64});
  run.template operator()<float>(
    "FLOAT", logical_type::make(type_id::FLOAT), cudf::data_type{cudf::type_id::FLOAT32});
}

TEST_CASE("nvrtc_jit - UINT64 add carry, sub underflow, and mul overflow at the 2^64 boundary",
          "[expression_evaluator][nvrtc_jit][ticket6]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const u64_t                  = logical_type::make(type_id::UBIGINT);
  auto const u64_max                = std::numeric_limits<std::uint64_t>::max();
  std::vector<std::uint64_t> a_vals = {u64_max - 1, 0ULL, u64_max, 1ULL << 63};
  std::vector<std::uint64_t> b_vals = {1ULL, 1ULL, 2ULL, 2ULL};
  auto col_a =
    make_bulk_column<std::uint64_t>(cudf::data_type{cudf::type_id::UINT64}, a_vals, {}, stream, mr);
  auto col_b =
    make_bulk_column<std::uint64_t>(cudf::data_type{cudf::type_id::UINT64}, b_vals, {}, stream, mr);
  cudf::table_view tv{{col_a->view(), col_b->view()}};

  auto make_try = [&](sirius::function_id fid) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, u64_t));
    args.push_back(make_ref_typed(1, u64_t));
    return make_unary(sirius::ast::unary_op::kind::op_try, make_func(fid, std::move(args), u64_t));
  };
  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  exprs.push_back(make_try(sirius::function_id::add));
  exprs.push_back(make_try(sirius::function_id::sub));
  exprs.push_back(make_try(sirius::function_id::mul));

  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto out = jit_exec.evaluate(tv);

  // add: (2^64 - 2) + 1 fits exactly; 0 + 1; 2^64 - 1 + 2 carries; 2^63 + 2 fits.
  CHECK(copy_valids_to_host(out->view().column(0)) == std::vector<bool>{true, true, false, true});
  auto const add_vals = copy_column_to_host<std::uint64_t>(out->view().column(0));
  CHECK(add_vals[0] == u64_max);
  CHECK(add_vals[1] == 1ULL);
  CHECK(add_vals[3] == (1ULL << 63) + 2ULL);
  // sub: 0 - 1 underflows; every other row is non-negative.
  CHECK(copy_valids_to_host(out->view().column(1)) == std::vector<bool>{true, false, true, true});
  auto const sub_vals = copy_column_to_host<std::uint64_t>(out->view().column(1));
  CHECK(sub_vals[0] == u64_max - 2);
  CHECK(sub_vals[2] == u64_max - 2);
  // mul: (2^64 - 2) * 1 fits; (2^64 - 1) * 2 and 2^63 * 2 overflow.
  CHECK(copy_valids_to_host(out->view().column(2)) == std::vector<bool>{true, true, false, false});
  auto const mul_vals = copy_column_to_host<std::uint64_t>(out->view().column(2));
  CHECK(mul_vals[0] == u64_max - 1);
  CHECK(mul_vals[1] == 0ULL);
}

TEST_CASE("nvrtc_jit - dividing by a literal power of ten equals the hardware division bit for bit",
          "[expression_evaluator][nvrtc_jit][decimal][round]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const nvrtc   = sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT};
  auto const dbl_t   = logical_type::make(type_id::DOUBLE);
  auto const bits_of = [](std::vector<double> const& values) {
    std::vector<std::uint64_t> bits;
    bits.reserve(values.size());
    for (double const v : values) {
      bits.push_back(v != v ? ~std::uint64_t{0} : std::bit_cast<std::uint64_t>(v));
    }
    return bits;
  };
  std::mt19937_64 rng{20261117};

  SECTION("round(x, n) for every kind of precision")
  {
    // DuckDB's RoundOperatorPrecision.
    auto const duckdb_round = [](double x, std::int32_t precision) {
      if (precision < 0) {
        double const modifier = std::pow(10.0, -static_cast<double>(precision));
        if (std::isinf(modifier)) { return std::isfinite(x) ? 0.0 : x; }
        double const rounded = std::round(x / modifier) * modifier;
        return std::isfinite(rounded) ? rounded : x;
      }
      double const modifier = std::pow(10.0, static_cast<double>(precision));
      double const rounded  = std::round(x * modifier) / modifier;
      return std::isfinite(rounded) ? rounded : x;
    };
    // 22 is the last precision whose modifier a double holds exactly; 308 is the last finite one,
    // at which the quotient of a small integer is subnormal; 400 has an infinite modifier.
    for (std::int32_t const precision :
         {0, 1, 2, 3, 7, 15, 16, 21, 22, 23, 24, 38, 300, 308, 400, -1, -2, -22, -308, -400}) {
      CAPTURE(precision);
      double const modifier = std::pow(10.0, std::abs(static_cast<double>(precision)));
      std::vector<double> values{0.0,
                                 -0.0,
                                 0.004,
                                 -0.004,
                                 0.005,
                                 -0.005,
                                 1.0,
                                 -1.0,
                                 2.5,
                                 -2.5,
                                 1e15,
                                 1e22,
                                 1e300,
                                 -1e300,
                                 std::numeric_limits<double>::max(),
                                 std::numeric_limits<double>::lowest(),
                                 std::numeric_limits<double>::min(),
                                 std::numeric_limits<double>::denorm_min(),
                                 std::numeric_limits<double>::infinity(),
                                 -std::numeric_limits<double>::infinity(),
                                 std::numeric_limits<double>::quiet_NaN()};
      for (int i = 0; i < 4096; ++i) {
        // Any bit pattern, a value with few decimals, a neighbor of a rounding tie, and a small
        // multiple of the modifier's reciprocal.
        values.push_back(std::bit_cast<double>(rng()));
        values.push_back(static_cast<double>(static_cast<std::int32_t>(rng())) / 1000.0);
        double const tie =
          (static_cast<double>(static_cast<std::int64_t>(rng()) >> 24) + 0.5) / modifier;
        values.push_back(std::nextafter(tie, (i & 1) != 0 ? HUGE_VAL : -HUGE_VAL));
        values.push_back(static_cast<double>(i - 2048) / modifier);
      }
      auto col =
        make_bulk_column<double>(cudf::data_type{cudf::type_id::FLOAT64}, values, {}, stream, mr);
      cudf::table_view const tv{{col->view()}};
      std::vector<std::unique_ptr<ast_node>> args;
      args.push_back(make_ref_typed(0, dbl_t));
      args.push_back(make_int_const(precision));
      auto const expr = make_func(sirius::function_id::round, std::move(args), dbl_t);
      std::array<sirius::ast::node const*, 1> const in = {expr.get()};
      auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
      REQUIRE(plan.has_value());
      REQUIRE(plan->is_direct());
      exp_executor exec(*expr, mr, stream, nvrtc);
      auto const out = exec.evaluate(tv);
      std::vector<double> expected;
      expected.reserve(values.size());
      for (double const v : values) {
        expected.push_back(duckdb_round(v, precision));
      }
      CHECK(bits_of(copy_column_to_host<double>(out->view().column(0))) == bits_of(expected));
    }
  }
}

TEST_CASE("nvrtc_jit - a multiplication and an addition of its product are fused only on request",
          "[expression_evaluator][nvrtc_jit][floating_point]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  // How many rows of one result hold what the two separately rounded operations return, what only
  // one fused multiply-add returns, and anything else.
  struct tally {
    std::size_t separate{0};
    std::size_t fused{0};
    std::size_t neither{0};
  };
  using tallies = std::map<std::string, tally>;

  // Evaluates every expression over new columns a, b and c, where each product a * b needs more
  // bits than the type holds and c is its rounded value. The differences of the product and c
  // cancel to exactly 0 where a fused multiply-add, which rounds once, returns the rounding error
  // of the product, which is never 0. The sum of the product and a is c + a where the fused one
  // may return a neighbor of it: the last bit is all the two can differ in when nothing cancels.
  auto const evaluate = [&]<typename T>(
                          cudf::type_id id, type_id sql_id, bool nullable, bool fuse) -> tallies {
    CAPTURE(sql_id, nullable, fuse);
    sirius::expression_query_policy const policy{.strategy = exp_strategy_enum::NVRTC_JIT,
                                                 .nvrtc_jit_fuse_multiply_add = fuse};
    int const digits = std::numeric_limits<T>::digits;
    std::mt19937_64 rng{20261118};
    std::vector<T> a, b, c;
    std::vector<bool> valids[3];
    for (int i = 0; i < 4096; ++i) {
      auto const significand = [&] {
        return static_cast<T>(
          1.0 + std::ldexp(static_cast<double>((rng() >> (65 - digits)) | 1U), 1 - digits));
      };
      a.push_back(significand());
      b.push_back(significand());
      c.push_back(a.back() * b.back());
      if (nullable) {
        valids[0].push_back(i % 7 != 0);
        valids[1].push_back(i % 11 != 0);
        valids[2].push_back(i % 13 != 0);
      }
    }
    auto const is_valid = [&](std::size_t i) {
      return !nullable || (valids[0][i] && valids[1][i] && valids[2][i]);
    };
    cudf::data_type const type{id};
    auto const col_a = make_bulk_column<T>(type, a, valids[0], stream, mr);
    auto const col_b = make_bulk_column<T>(type, b, valids[1], stream, mr);
    auto const col_c = make_bulk_column<T>(type, c, valids[2], stream, mr);
    cudf::table_view const tv{{col_a->view(), col_b->view(), col_c->view()}};
    auto const sql_type = logical_type::make(sql_id);
    auto const call     = [&](sirius::function_id fid, auto... operands) {
      std::vector<std::unique_ptr<ast_node>> args;
      (args.push_back(std::move(operands)), ...);
      return make_func(fid, std::move(args), sql_type);
    };
    auto const ref     = [&](int column) { return make_ref_typed(column, sql_type); };
    auto const product = [&] { return call(sirius::function_id::mul, ref(0), ref(1)); };
    auto const project = [&](std::unique_ptr<ast_node> const& expr) {
      std::array<sirius::ast::node const*, 1> const in = {expr.get()};
      auto const plan                                  = sirius::nvrtc::plan_project_sink(in, tv);
      REQUIRE(plan.has_value());
      REQUIRE(plan->is_direct());
      exp_executor exec(*expr, mr, stream, policy);
      auto values = copy_column_to_host<T>(exec.evaluate(tv)->view().column(0));
      REQUIRE(values.size() == a.size());
      return values;
    };

    tallies result;
    // Each has the value `sign * (a * b - c)`.
    std::vector<std::tuple<std::string, T, std::unique_ptr<ast_node>>> differences;
    differences.emplace_back("a * b - c", T{1}, call(sirius::function_id::sub, product(), ref(2)));
    differences.emplace_back("c - a * b", T{-1}, call(sirius::function_id::sub, ref(2), product()));
    differences.emplace_back(
      "a * b + -c",
      T{1},
      call(sirius::function_id::add, product(), call(sirius::function_id::negate, ref(2))));
    for (auto const& [name, sign, expr] : differences) {
      auto const values = project(expr);
      auto& counts      = result[name];
      for (std::size_t i = 0; i < values.size(); ++i) {
        if (!is_valid(i)) { continue; }
        if (values[i] == T{0}) {
          ++counts.separate;
        } else if (values[i] == sign * std::fma(a[i], b[i], -c[i])) {
          ++counts.fused;
        } else {
          ++counts.neither;
        }
      }
    }
    {
      auto const values = project(call(sirius::function_id::add, product(), ref(0)));
      auto& counts      = result["a * b + a"];
      for (std::size_t i = 0; i < values.size(); ++i) {
        if (!is_valid(i)) { continue; }
        T const separate    = c[i] + a[i];
        bool const neighbor = values[i] == std::nextafter(separate, T{0}) ||
                              values[i] == std::nextafter(separate, std::numeric_limits<T>::max());
        if (values[i] == separate) {
          ++counts.separate;
        } else if (neighbor && values[i] == std::fma(a[i], b[i], a[i])) {
          ++counts.fused;
        } else {
          ++counts.neither;
        }
      }
    }
    {
      auto const predicate =
        make_cmp(sirius::comparison_type::not_equal,
                 call(sirius::function_id::sub, product(), ref(2)),
                 std::make_unique<ast_node>(sirius::ast::constant{sirius::value{T{0}}, sql_type}));
      auto const plan = sirius::nvrtc::plan_filter_sink(*predicate, tv);
      REQUIRE(plan.has_value());
      REQUIRE(plan->is_direct());
      exp_executor exec(*predicate, mr, stream, policy);
      auto const kept        = static_cast<std::size_t>(exec.select(tv)->num_rows());
      std::size_t valid_rows = 0;
      for (std::size_t i = 0; i < a.size(); ++i) {
        valid_rows += is_valid(i) ? 1 : 0;
      }
      REQUIRE(kept <= valid_rows);
      result["WHERE a * b - c <> 0"] = {.separate = valid_rows - kept, .fused = kept};
    }
    return result;
  };
  auto const for_each_input = [&](bool fuse, auto const& check) {
    for (bool const nullable : {false, true}) {
      check(evaluate.template operator()<double>(
        cudf::type_id::FLOAT64, type_id::DOUBLE, nullable, fuse));
      check(evaluate.template operator()<float>(
        cudf::type_id::FLOAT32, type_id::FLOAT, nullable, fuse));
    }
  };

  SECTION("by default every result is that of the separately rounded operations")
  {
    for_each_input(/*fuse=*/false, [](tallies const& result) {
      for (auto const& [name, counts] : result) {
        CAPTURE(name);
        CHECK(counts.separate > 0);
        CHECK(counts.fused == 0);
        CHECK(counts.neither == 0);
      }
    });
  }

  SECTION(
    "with nvrtc_jit_fuse_multiply_add a result is the fused one or the separately rounded one")
  {
    // Which operations the compiler fuses is its choice, so only the results it may return are
    // fixed. That the NVRTC of the pinned CUDA toolkit fuses in a projection and in the filter is
    // the evidence that the option reached both kernels. Another NVRTC version or target
    // architecture may fuse neither of these expressions without any defect in Sirius; the two
    // checks below then need other expressions.
    for_each_input(/*fuse=*/true, [](tallies const& result) {
      std::size_t fused_projections = 0;
      for (auto const& [name, counts] : result) {
        CAPTURE(name);
        CHECK(counts.neither == 0);
        if (!name.starts_with("WHERE")) { fused_projections += counts.fused; }
      }
      CHECK(fused_projections > 0);
      CHECK(result.at("WHERE a * b - c <> 0").fused > 0);
    });
  }

  SECTION("a kernel compiled one way never serves an evaluation that asks for the other")
  {
    // The generated source is the same both ways, so only the compile option tells the kernels
    // apart: in the evaluator's table of resolved kernels, in the in-memory kernel cache, and,
    // after clear() has emptied both, in the disk cache when the process has one.
    auto const check = [&](bool fuse) {
      CAPTURE(fuse);
      auto const result =
        evaluate.template operator()<double>(cudf::type_id::FLOAT64, type_id::DOUBLE, false, fuse);
      for (auto const* name : {"a * b - c", "WHERE a * b - c <> 0"}) {
        CAPTURE(name);
        auto const& counts = result.at(name);
        CHECK(counts.neither == 0);
        CHECK((fuse ? counts.separate : counts.fused) == 0);
      }
    };
    for (bool const fuse : {false, true, false, true}) {
      check(fuse);
    }
    codegen::jit::KernelCache::instance().clear();
    for (bool const fuse : {true, false, true}) {
      check(fuse);
    }
  }
}

TEST_CASE("nvrtc_jit - decimal division computes the extra output-scale digits exactly",
          "[expression_evaluator][nvrtc_jit][decimal]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const dec18_2              = logical_type::make_decimal(18, 2);
  auto const dec18_4              = logical_type::make_decimal(18, 4);
  std::vector<std::int64_t> vals  = {100, 200, -100, 123};      // 1.00, 2.00, -1.00, 1.23
  std::vector<std::int64_t> vals4 = {12345, -12345, 99999, 5};  // 1.2345, -1.2345, 9.9999, 0.0005
  auto col2                       = make_bulk_column<std::int64_t>(
    cudf::data_type{cudf::type_id::DECIMAL64, -2}, vals, {}, stream, mr);
  auto col4 = make_bulk_column<std::int64_t>(
    cudf::data_type{cudf::type_id::DECIMAL64, -4}, vals4, {}, stream, mr);
  cudf::table_view tv{{col2->view(), col4->view()}};

  auto make_div = [&](std::unique_ptr<ast_node> l, std::unique_ptr<ast_node> r, logical_type ret) {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(std::move(l));
    args.push_back(std::move(r));
    return make_func(sirius::function_id::div, std::move(args), ret);
  };
  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  // scale 2 / scale 2 -> scale 4: the two extra digits are computed, not zero-filled.
  exprs.push_back(make_div(make_ref_typed(0, dec18_2), make_dec64_const(300, 18, 2), dec18_4));
  // scale 2 / scale 0 -> scale 4.
  exprs.push_back(make_div(make_ref_typed(0, dec18_2), make_dec64_const(2, 18, 0), dec18_4));
  // scale 4 / scale 1 -> scale 2: the natural quotient (scale 3) is divided down (truncation).
  exprs.push_back(make_div(make_ref_typed(1, dec18_4), make_dec64_const(10, 18, 1), dec18_2));

  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto out = jit_exec.evaluate(tv);
  CHECK(copy_column_to_host<std::int64_t>(out->view().column(0)) ==
        std::vector<std::int64_t>{3333, 6666, -3333, 4100});
  CHECK(copy_column_to_host<std::int64_t>(out->view().column(1)) ==
        std::vector<std::int64_t>{5000, 10000, -5000, 6150});
  CHECK(copy_column_to_host<std::int64_t>(out->view().column(2)) ==
        std::vector<std::int64_t>{123, -123, 999, 0});
}

TEST_CASE("nvrtc_jit - an overflow error names the operations that can overflow",
          "[expression_evaluator][nvrtc_jit][overflow_message]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto const integer = logical_type::make(type_id::INTEGER);
  auto col           = make_nullable_rep_column<int32_t>(
    *space, cudf::data_type{cudf::type_id::INT32}, {1, std::numeric_limits<int32_t>::min()}, 0);
  auto const input = cudf::table_view{{col->view()}};
  auto const abs_x = [&] {
    std::vector<std::unique_ptr<sirius::ast::node>> args;
    args.push_back(make_ref_typed(0, integer));
    return make_func(sirius::function_id::abs, std::move(args), integer);
  };
  std::string const prefix = "[expression_evaluator]: Overflow in NVRTC evaluation of ";

  SECTION("a projection with one overflow site names it exactly")
  {
    auto const expr = abs_x();
    REQUIRE_THROWS_WITH(run_native_ast(*space, expr.get(), input, exp_strategy_enum::NVRTC_JIT),
                        prefix + "abs(INTEGER) -> INTEGER");
  }

  SECTION("a projection with several overflow sites lists them as candidates")
  {
    std::vector<std::unique_ptr<sirius::ast::node>> args;
    args.push_back(abs_x());
    args.push_back(make_int_const(2));
    auto const expr = make_func(sirius::function_id::mul, std::move(args), integer);
    REQUIRE_THROWS_WITH(run_native_ast(*space, expr.get(), input, exp_strategy_enum::NVRTC_JIT),
                        prefix + "one of: abs(INTEGER) -> INTEGER; INTEGER * INTEGER -> INTEGER");
  }

  SECTION("a filter names the overflow sites of its predicate")
  {
    auto const predicate = make_cmp(sirius::comparison_type::gt, abs_x(), make_int_const(0));
    exp_executor executor(*predicate,
                          get_resource_ref(*space),
                          cudf::get_default_stream(),
                          sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    REQUIRE_THROWS_WITH(executor.select(input), prefix + "abs(INTEGER) -> INTEGER");
  }
}
