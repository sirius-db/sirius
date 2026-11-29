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
 * @file test_nvrtc_predicates.cpp
 * @brief `NVRTC_JIT` comparisons and the operations that choose between operands: AND, OR, NOT,
 * BETWEEN, IN, CASE and COALESCE, with their NULL rules and lazy evaluation.
 */

// test
#include "ast_test_support.hpp"

#include <catch.hpp>
#include <utils/expression_evaluator_test_utils.hpp>

// sirius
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
#include <cudf/null_mask.hpp>

#include <cuda_runtime_api.h>

// standard library
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

using namespace sirius::expr_test;
using sirius::logical_type;
using sirius::type_id;

TEST_CASE("nvrtc_jit - comparisons, IS [NOT] DISTINCT FROM, BETWEEN, NOT, and IS [NOT] NULL",
          "[expression_evaluator][nvrtc_jit][ticket6][narrow_domain]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  // Nullable columns to test all comparison operators, DISTINCT FROM, BETWEEN, NOT, IS [NOT] NULL
  std::vector<std::int32_t> a_vals = {10, 20, 30, 99, 99, 50};
  std::vector<bool> a_valids       = {true, true, true, false, false, true};
  std::vector<std::int32_t> b_vals = {10, 25, 20, 99, 30, 50};
  std::vector<bool> b_valids       = {true, true, true, false, true, false};

  auto batch = make_two_int32_batch_with_nulls(*space, a_vals, a_valids, b_vals, b_valids);
  auto ro    = batch->to_read_only();
  auto tv    = ro.get_data()->cast<gpu_table_representation>().get_table_view();

  auto const int_t = logical_type::make(type_id::INTEGER);

  duckdb::vector<std::unique_ptr<ast_node>> exprs;
  exprs.push_back(
    make_cmp(sirius::comparison_type::equal, make_ref_typed(0, int_t), make_ref_typed(1, int_t)));
  exprs.push_back(make_cmp(
    sirius::comparison_type::not_equal, make_ref_typed(0, int_t), make_ref_typed(1, int_t)));
  exprs.push_back(
    make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_ref_typed(1, int_t)));
  exprs.push_back(
    make_cmp(sirius::comparison_type::le, make_ref_typed(0, int_t), make_ref_typed(1, int_t)));
  exprs.push_back(
    make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_ref_typed(1, int_t)));
  exprs.push_back(
    make_cmp(sirius::comparison_type::ge, make_ref_typed(0, int_t), make_ref_typed(1, int_t)));
  exprs.push_back(make_cmp(
    sirius::comparison_type::distinct_from, make_ref_typed(0, int_t), make_ref_typed(1, int_t)));
  exprs.push_back(make_cmp(sirius::comparison_type::not_distinct_from,
                           make_ref_typed(0, int_t),
                           make_ref_typed(1, int_t)));
  exprs.push_back(
    make_between(make_ref_typed(0, int_t), make_int_const(10), make_int_const(30), true, true));
  exprs.push_back(
    make_between(make_ref_typed(0, int_t), make_int_const(10), make_int_const(30), false, false));
  exprs.push_back(make_unary(
    sirius::ast::unary_op::kind::op_not,
    make_cmp(sirius::comparison_type::equal, make_ref_typed(0, int_t), make_int_const(20))));
  exprs.push_back(make_unary(sirius::ast::unary_op::kind::op_is_null, make_ref_typed(0, int_t)));
  exprs.push_back(
    make_unary(sirius::ast::unary_op::kind::op_is_not_null, make_ref_typed(0, int_t)));

  exp_executor mat_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
  auto mat_out = mat_exec.evaluate(tv);
  REQUIRE(mat_out != nullptr);

  exp_executor jit_exec(
    exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
  auto jit_out = jit_exec.evaluate(tv);
  REQUIRE(jit_out != nullptr);

  REQUIRE(jit_out->num_columns() == mat_out->num_columns());
  for (cudf::size_type c = 0; c < jit_out->num_columns(); ++c) {
    CAPTURE(c);
    auto const jcol = jit_out->view().column(c);
    auto const mcol = mat_out->view().column(c);
    CHECK(jcol.null_count() == mcol.null_count());
    auto const jvalids = copy_valids_to_host(jcol);
    auto const mvalids = copy_valids_to_host(mcol);
    REQUIRE(jvalids == mvalids);
    auto const jv = copy_bool_column_to_host(jcol);
    auto const mv = copy_bool_column_to_host(mcol);
    for (std::size_t r = 0; r < jv.size(); ++r) {
      if (jvalids[r]) { CHECK(jv[r] == mv[r]); }
    }
  }

  SECTION(
    "narrow-domain comparison and BETWEEN preserve narrow_domain_comparison_count under NVRTC_JIT")
  {
    auto const bigint_t                = logical_type::make(type_id::BIGINT);
    auto const date_t                  = logical_type::make(type_id::DATE);
    std::vector<std::int16_t> narrow_a = {-10, 5, 15, 20, 100};
    std::vector<std::int16_t> narrow_b = {-5, 5, 20, 10, 100};
    auto col_na = make_carrier_column(*space, cudf::data_type{cudf::type_id::INT16}, narrow_a);
    auto col_nb = make_carrier_column(*space, cudf::data_type{cudf::type_id::INT16}, narrow_b);
    cudf::table_view narrow_tv{{col_na->view(), col_nb->view()}};

    duckdb::vector<std::unique_ptr<ast_node>> narrow_exprs;
    // 1. narrow ref vs constant
    narrow_exprs.push_back(
      make_cmp(sirius::comparison_type::gt, make_ref_typed(0, bigint_t), make_bigint_const(10)));
    // 2. narrow ref vs narrow ref
    narrow_exprs.push_back(
      make_cmp(sirius::comparison_type::le, make_ref_typed(0, date_t), make_ref_typed(1, date_t)));
    // 3. narrow BETWEEN
    narrow_exprs.push_back(make_between(
      make_ref_typed(0, bigint_t), make_bigint_const(0), make_bigint_const(20), true, false));

    exp_executor narrow_mat(
      narrow_exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
    auto n_mat_out = narrow_mat.evaluate(narrow_tv);

    exp_executor narrow_jit(
      narrow_exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    auto n_jit_out = narrow_jit.evaluate(narrow_tv);

    CHECK(narrow_jit.restored_reference_cast_count_for_testing() == 0);
    CHECK(narrow_jit.narrow_domain_comparison_count_for_testing() == 3);
    CHECK(narrow_mat.narrow_domain_comparison_count_for_testing() == 3);

    for (cudf::size_type c = 0; c < 3; ++c) {
      CHECK(copy_bool_column_to_host(n_jit_out->view().column(c)) ==
            copy_bool_column_to_host(n_mat_out->view().column(c)));
    }
  }

  SECTION(
    "select() with NVRTC_JIT evaluates comparison, BETWEEN, NOT, and IS [NOT] NULL predicates")
  {
    auto pred =
      make_between(make_ref_typed(0, int_t), make_int_const(15), make_int_const(50), true, true);
    exp_executor sel_mat(
      *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
    exp_executor sel_jit(
      *pred, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});

    auto sel_mat_out = sel_mat.select(tv);
    auto sel_jit_out = sel_jit.select(tv);
    REQUIRE(sel_jit_out->num_rows() == sel_mat_out->num_rows());
    CHECK(copy_column_to_host<std::int32_t>(sel_jit_out->view().column(0)) ==
          copy_column_to_host<std::int32_t>(sel_mat_out->view().column(0)));
  }
}

TEST_CASE("nvrtc_jit - conjunction, case_expr, coalesce, and in_list match MATERIALIZE",
          "[expression_evaluator][nvrtc_jit][ticket7]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  // Column 0: nullable INT32 (with Carrier Restoration from INT16!)
  // Column 1: nullable INT32
  std::vector<std::int16_t> col0_vals = {10, 20, 30, 40, 50, 10, 20, 30};
  std::vector<bool> col0_valids       = {true, false, true, false, true, true, false, false};
  std::vector<std::int32_t> col1_vals = {10, 25, 99, 40, 55, 99, 20, 99};
  std::vector<bool> col1_valids       = {true, true, false, false, true, false, true, false};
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

  auto mask1             = cudf::create_null_mask(n_rows, cudf::mask_state::ALL_VALID, stream, mr);
  auto* mptr1            = static_cast<cudf::bitmask_type*>(mask1.data());
  cudf::size_type nulls1 = 0;
  for (cudf::size_type i = 0; i < n_rows; ++i) {
    if (!col1_valids[i]) {
      cudf::set_null_mask(mptr1, i, i + 1, false, stream);
      ++nulls1;
    }
  }
  auto col1 = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, n_rows, std::move(mask1), nulls1, stream, mr);
  REQUIRE(cudaMemcpy(col1->mutable_view().data<std::int32_t>(),
                     col1_vals.data(),
                     n_rows * sizeof(std::int32_t),
                     cudaMemcpyHostToDevice) == cudaSuccess);

  cudf::table_view tv{{col0->view(), col1->view()}};

  auto const int_t  = logical_type::make(type_id::INTEGER);
  auto const bool_t = logical_type::make(type_id::BOOLEAN);

  duckdb::vector<std::unique_ptr<ast_node>> exprs;

  // 0: Kleene AND: (col0 == 10) AND (col1 == 10)
  {
    std::vector<std::unique_ptr<ast_node>> ch;
    ch.push_back(
      make_cmp(sirius::comparison_type::equal, make_ref_typed(0, int_t), make_int_const(10)));
    ch.push_back(
      make_cmp(sirius::comparison_type::equal, make_ref_typed(1, int_t), make_int_const(10)));
    exprs.push_back(make_conj(sirius::ast::conjunction::kind::op_and, std::move(ch)));
  }

  // 1: Kleene OR: (col0 == 10) OR (col1 == 25) OR NULL
  {
    std::vector<std::unique_ptr<ast_node>> ch;
    ch.push_back(
      make_cmp(sirius::comparison_type::equal, make_ref_typed(0, int_t), make_int_const(10)));
    ch.push_back(
      make_cmp(sirius::comparison_type::equal, make_ref_typed(1, int_t), make_int_const(25)));
    ch.push_back(make_null_const(bool_t));
    exprs.push_back(make_conj(sirius::ast::conjunction::kind::op_or, std::move(ch)));
  }

  // 2: CASE WHEN col0 == 10 THEN col1 WHEN col1 == 25 THEN col0 ELSE -1 END
  {
    std::vector<sirius::ast::case_expr::when_then> cases;
    cases.push_back(
      {make_cmp(sirius::comparison_type::equal, make_ref_typed(0, int_t), make_int_const(10)),
       make_ref_typed(1, int_t)});
    cases.push_back(
      {make_cmp(sirius::comparison_type::equal, make_ref_typed(1, int_t), make_int_const(25)),
       make_ref_typed(0, int_t)});
    exprs.push_back(std::make_unique<ast_node>(
      sirius::ast::case_expr{std::move(cases), make_int_const(-1), int_t}));
  }

  // 3: COALESCE(col0, col1, 999)
  {
    std::vector<std::unique_ptr<ast_node>> ch;
    ch.push_back(make_ref_typed(0, int_t));
    ch.push_back(make_ref_typed(1, int_t));
    ch.push_back(make_int_const(999));
    exprs.push_back(make_coalesce(std::move(ch), int_t));
  }

  // 4: COALESCE(col0, col1) (leaving residual nulls)
  {
    std::vector<std::unique_ptr<ast_node>> ch;
    ch.push_back(make_ref_typed(0, int_t));
    ch.push_back(make_ref_typed(1, int_t));
    exprs.push_back(make_coalesce(std::move(ch), int_t));
  }

  // 5: col0 IN (10, 30, 50) (all constants)
  {
    std::vector<std::unique_ptr<ast_node>> vals;
    vals.push_back(make_int_const(10));
    vals.push_back(make_int_const(30));
    vals.push_back(make_int_const(50));
    exprs.push_back(make_in(make_ref_typed(0, int_t), std::move(vals), /*negated=*/false));
  }

  // 6: col0 NOT IN (10, 30, 50) (all constants)
  {
    std::vector<std::unique_ptr<ast_node>> vals;
    vals.push_back(make_int_const(10));
    vals.push_back(make_int_const(30));
    vals.push_back(make_int_const(50));
    exprs.push_back(make_in(make_ref_typed(0, int_t), std::move(vals), /*negated=*/true));
  }

  // 7: col0 IN (col1) (column haystack)
  {
    std::vector<std::unique_ptr<ast_node>> vals;
    vals.push_back(make_ref_typed(1, int_t));
    exprs.push_back(make_in(make_ref_typed(0, int_t), std::move(vals), /*negated=*/false));
  }

  // 8: col0 NOT IN (col1) (column haystack)
  {
    std::vector<std::unique_ptr<ast_node>> vals;
    vals.push_back(make_ref_typed(1, int_t));
    exprs.push_back(make_in(make_ref_typed(0, int_t), std::move(vals), /*negated=*/true));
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
  // NVRTC_JIT must compile all 9 expressions in a single kernel and restore col0 in registers!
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
    if (jcol.type().id() == cudf::type_id::BOOL8) {
      auto const jv = copy_bool_column_to_host(jcol);
      auto const mv = copy_bool_column_to_host(mcol);
      for (std::size_t r = 0; r < jv.size(); ++r) {
        if (jvalids[r]) { CHECK(jv[r] == mv[r]); }
      }
    } else {
      auto const jv = copy_column_to_host<std::int32_t>(jcol);
      auto const mv = copy_column_to_host<std::int32_t>(mcol);
      for (std::size_t r = 0; r < jv.size(); ++r) {
        if (jvalids[r]) { CHECK(jv[r] == mv[r]); }
      }
    }
  }
}

TEST_CASE("nvrtc_jit - lazy branching and poison-safe control flow for CASE, COALESCE, AND/OR, IN",
          "[expression_evaluator][nvrtc_jit][ticket7]")
{
  auto* space = get_default_gpu_space();
  REQUIRE(space != nullptr);
  auto stream = cudf::get_default_stream();
  auto mr     = get_resource_ref(*space);

  auto const int_t   = logical_type::make(type_id::INTEGER);
  auto const bool_t  = logical_type::make(type_id::BOOLEAN);
  auto const int_max = std::numeric_limits<std::int32_t>::max();

  // Helper: overflowing sub-expression `col0 + INT_MAX` (overflows whenever col0 > 0)
  auto make_ovf_int = [&]() {
    std::vector<std::unique_ptr<ast_node>> args;
    args.push_back(make_ref_typed(0, int_t));
    args.push_back(make_int_const(int_max));
    return make_func(sirius::function_id::add, std::move(args), int_t);
  };

  // Helper: overflowing boolean sub-expression `(col0 + INT_MAX) > 0`
  auto make_ovf_bool = [&]() {
    return make_cmp(sirius::comparison_type::gt, make_ovf_int(), make_int_const(0));
  };

  auto eval_one_col = [&](std::vector<std::int32_t> const& vals,
                          std::vector<bool> const& valids,
                          ast_node const& expr) {
    auto batch = make_int32_batch_with_nulls(*space, vals, valids);
    auto ro    = batch->to_read_only();
    auto tv    = ro.get_data()->cast<gpu_table_representation>().get_table_view();
    exp_executor exec(
      expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    return exec.evaluate(tv);
  };

  // Filters with `expr` as its predicate and returns the number of surviving rows.
  auto select_one_col = [&](std::vector<std::int32_t> const& vals,
                            std::vector<bool> const& valids,
                            ast_node const& expr) {
    auto batch = make_int32_batch_with_nulls(*space, vals, valids);
    auto ro    = batch->to_read_only();
    auto tv    = ro.get_data()->cast<gpu_table_representation>().get_table_view();
    exp_executor exec(
      expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
    return exec.select(tv)->num_rows();
  };

  SECTION(
    "Kleene AND/OR: a projection evaluates every operand, a filter or CASE WHEN condition skips a "
    "decided one")
  {
    // col0 = {10, 20}: col0 + INT_MAX overflows on both rows! Like DuckDB, a projection evaluates
    // every AND/OR operand on every row, while a filter predicate or a CASE WHEN condition runs a
    // later operand only on the rows the earlier ones leave undecided.
    // 1. FALSE AND (col0 + INT_MAX > 0) throws in a projection and keeps no row in a filter.
    {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(
        make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(0)));
      ch.push_back(make_ovf_bool());
      auto expr = make_conj(sirius::ast::conjunction::kind::op_and, std::move(ch));
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 0);
    }

    // 2. (col0 + INT_MAX > 0) AND FALSE throws: the left operand is evaluated on every row, so its
    // overflow is an error even though the FALSE right operand decides the value.
    {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(make_ovf_bool());
      ch.push_back(
        make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(0)));
      auto expr = make_conj(sirius::ast::conjunction::kind::op_and, std::move(ch));
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
    }

    // 3. TRUE OR (col0 + INT_MAX > 0) throws in a projection and keeps every row in a filter.
    {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(
        make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(0)));
      ch.push_back(make_ovf_bool());
      auto expr = make_conj(sirius::ast::conjunction::kind::op_or, std::move(ch));
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 2);
    }

    // 4. (col0 + INT_MAX > 0) OR TRUE throws: the left operand is evaluated on every row, so its
    // overflow is an error even though the TRUE right operand decides the value.
    {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(make_ovf_bool());
      ch.push_back(
        make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(0)));
      auto expr = make_conj(sirius::ast::conjunction::kind::op_or, std::move(ch));
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
    }

    // 5. Undominated overflow: TRUE AND (col0 + INT_MAX > 0) throws invalid_input_exception!
    {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(
        make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(0)));
      ch.push_back(make_ovf_bool());
      auto expr = make_conj(sirius::ast::conjunction::kind::op_and, std::move(ch));
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
    }

    // 6. NULL AND (col0 + INT_MAX > 0) throws in a projection. A filter runs a later AND operand
    // only on rows where every earlier one is TRUE, as DuckDB does, so it keeps no row.
    {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(make_null_const(bool_t));
      ch.push_back(make_ovf_bool());
      auto expr = make_conj(sirius::ast::conjunction::kind::op_and, std::move(ch));
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 0);
    }

    // 7. col0 BETWEEN (col0 + INT_MAX) AND -1 throws: BETWEEN evaluates both bounds on every row,
    // so the lower bound's overflow is an error even though the FALSE upper bound decides the
    // value. The NULL row keeps the input nullable, which takes the three-valued path.
    {
      auto expr = make_between(make_ref_typed(0, int_t),
                               make_ovf_int(),
                               make_int_const(-1),
                               /*lower_inclusive=*/true,
                               /*upper_inclusive=*/true);
      REQUIRE_THROWS_AS(eval_one_col({10, 20, 0}, {true, true, false}, *expr),
                        sirius::invalid_input_exception);
    }

    // 8. CASE WHEN (col0 < 0) AND (col0 + INT_MAX > 0) THEN 1 ELSE 0 END -> 0: the WHEN condition
    // skips the overflowing operand like a filter does.
    {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(
        make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(0)));
      ch.push_back(make_ovf_bool());
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(
        {make_conj(sirius::ast::conjunction::kind::op_and, std::move(ch)), make_int_const(1)});
      auto expr = std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_int_const(0), int_t});
      auto out = eval_one_col({10, 20}, {true, true}, *expr);
      CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
            std::vector<std::int32_t>{0, 0});
    }
  }

  SECTION(
    "a filter runs an operand that can raise only on the rows the earlier operands leave "
    "undecided, whatever the operands between them that cannot raise")
  {
    // An operand that cannot raise runs on every row, decided or not. It must leave an operand that
    // can raise running exactly where DuckDB's Select evaluates it. col0 + INT_MAX overflows for
    // every col0 > 0.
    auto const conj = [&](sirius::ast::conjunction::kind kind, auto... operands) {
      std::vector<std::unique_ptr<ast_node>> ch;
      (ch.push_back(std::move(operands)), ...);
      return make_conj(kind, std::move(ch));
    };
    auto const col0_cmp = [&](sirius::comparison_type op, std::int32_t constant) {
      return make_cmp(op, make_ref_typed(0, int_t), make_int_const(constant));
    };
    constexpr auto op_and = sirius::ast::conjunction::kind::op_and;
    constexpr auto op_or  = sirius::ast::conjunction::kind::op_or;
    constexpr auto lt     = sirius::comparison_type::lt;
    constexpr auto gt     = sirius::comparison_type::gt;

    // 1. AND: the first operand is FALSE on the row that would overflow, TRUE on the other.
    {
      auto expr = conj(op_and, col0_cmp(lt, 0), col0_cmp(gt, -100), make_ovf_bool());
      CHECK(select_one_col({10, -5}, {true, true}, *expr) == 1);
    }
    // 2. AND: the middle operand is the one that decides the row.
    {
      auto expr = conj(op_and, col0_cmp(gt, 0), col0_cmp(lt, 0), make_ovf_bool());
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 0);
    }
    // 3. AND after a NULL: Select stops at the first operand that is not TRUE, whether the middle
    // operand then makes the Kleene value FALSE or leaves it NULL.
    {
      auto expr = conj(op_and, make_null_const(bool_t), col0_cmp(lt, 0), make_ovf_bool());
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 0);
      expr = conj(op_and, make_null_const(bool_t), col0_cmp(gt, 0), make_ovf_bool());
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 0);
    }
    // 4. AND with every earlier operand TRUE: the operand that can raise runs, and raises.
    {
      auto expr = conj(op_and, col0_cmp(gt, 0), col0_cmp(lt, 100), make_ovf_bool());
      REQUIRE_THROWS_AS(select_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
    }
    // 5. OR: the first or the middle operand is TRUE, so the last one never runs.
    {
      auto expr = conj(op_or, col0_cmp(gt, 0), col0_cmp(lt, -100), make_ovf_bool());
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 2);
      expr = conj(op_or, col0_cmp(lt, 0), col0_cmp(gt, 0), make_ovf_bool());
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 2);
      expr = conj(op_or, make_null_const(bool_t), col0_cmp(gt, 0), make_ovf_bool());
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 2);
    }
    // 6. OR with no earlier operand TRUE: the operand that can raise runs, and raises.
    {
      auto expr = conj(op_or, col0_cmp(lt, 0), col0_cmp(gt, 100), make_ovf_bool());
      REQUIRE_THROWS_AS(select_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
      expr = conj(op_or, make_null_const(bool_t), col0_cmp(lt, 0), make_ovf_bool());
      REQUIRE_THROWS_AS(select_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
    }
    // 7. Nested: an inner AND or OR of operands that cannot raise decides for the outer one.
    {
      auto expr = conj(
        op_and, conj(op_or, col0_cmp(gt, 0), col0_cmp(lt, -100)), col0_cmp(lt, 0), make_ovf_bool());
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 0);
      expr = conj(op_or, conj(op_and, col0_cmp(gt, 0), col0_cmp(lt, 100)), make_ovf_bool());
      CHECK(select_one_col({10, 20}, {true, true}, *expr) == 2);
      expr = conj(op_or, conj(op_and, col0_cmp(lt, 0), col0_cmp(gt, -100)), make_ovf_bool());
      REQUIRE_THROWS_AS(select_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
    }
    // 8. A CASE WHEN condition skips the operand like a filter does.
    {
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(
        {conj(op_and, col0_cmp(lt, 0), col0_cmp(gt, -100), make_ovf_bool()), make_int_const(1)});
      auto expr = std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_int_const(0), int_t});
      auto out = eval_one_col({10, -5}, {true, true}, *expr);
      CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
            std::vector<std::int32_t>{0, 1});
    }
  }

  SECTION(
    "an operand that runs on a row the earlier operands decide still raises only for the work it "
    "selects on that row")
  {
    // col0 = {10, -5}: col0 < 0 decides the AND for the first row, the only row on which
    // col0 + INT_MAX overflows.
    auto const decided_and = [&](std::unique_ptr<ast_node> later_value) {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(
        make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(0)));
      ch.push_back(
        make_cmp(sirius::comparison_type::gt, std::move(later_value), make_int_const(0)));
      return make_conj(sirius::ast::conjunction::kind::op_and, std::move(ch));
    };
    auto const projected = [&](ast_node const& expr) {
      auto const out = eval_one_col({10, -5}, {true, true}, expr);
      return copy_column_to_host<std::int8_t>(out->view().column(0));
    };

    // 1. TRY turns the overflow into NULL, so the operand cannot raise and a filter runs it on
    // both rows.
    {
      auto expr = decided_and(make_unary(sirius::ast::unary_op::kind::op_try, make_ovf_int()));
      CHECK(select_one_col({10, -5}, {true, true}, *expr) == 1);
      CHECK(projected(*expr) == std::vector<std::int8_t>{0, 1});
    }
    // 2. A projection runs a CASE that can raise on both rows. The CASE does not take its
    // overflowing branch on the first row.
    {
      std::vector<sirius::ast::case_expr::when_then> whens;
      whens.push_back(
        {make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(0)),
         make_ovf_int()});
      auto expr = decided_and(std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(whens), make_int_const(0), int_t}));
      CHECK(projected(*expr) == std::vector<std::int8_t>{0, 1});
      CHECK(select_one_col({10, -5}, {true, true}, *expr) == 1);
    }
    // 3. A projection runs a COALESCE that can raise on both rows. Its first value is never NULL,
    // so it never reaches the overflowing fallback.
    {
      std::vector<std::unique_ptr<ast_node>> values;
      values.push_back(make_ref_typed(0, int_t));
      values.push_back(make_ovf_int());
      auto expr = decided_and(make_coalesce(std::move(values), int_t));
      CHECK(projected(*expr) == std::vector<std::int8_t>{0, 0});
      CHECK(select_one_col({10, -5}, {true, true}, *expr) == 0);
    }
  }

  SECTION("CASE WHEN: overflow in unselected THEN/ELSE or later WHEN does not throw")
  {
    // col0 = {10, 20}: col0 > 0 is TRUE for all rows.
    // 1. Overflow in ELSE branch when WHEN is TRUE -> does NOT throw!
    {
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(
        {make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(0)),
         make_ref_typed(0, int_t)});
      auto expr =
        std::make_unique<ast_node>(sirius::ast::case_expr{std::move(cases), make_ovf_int(), int_t});
      auto out = eval_one_col({10, 20}, {true, true}, *expr);
      CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
            std::vector<std::int32_t>{10, 20});
    }

    // 2. Overflow in unselected THEN branch when WHEN is FALSE -> does NOT throw!
    {
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(
        {make_cmp(sirius::comparison_type::lt, make_ref_typed(0, int_t), make_int_const(0)),
         make_ovf_int()});
      auto expr = std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_ref_typed(0, int_t), int_t});
      auto out = eval_one_col({10, 20}, {true, true}, *expr);
      CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
            std::vector<std::int32_t>{10, 20});
    }

    // 3. Overflow in second WHEN condition after first WHEN matched -> does NOT throw!
    {
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(
        {make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(0)),
         make_int_const(100)});
      cases.push_back({make_ovf_bool(), make_int_const(200)});
      auto expr = std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_int_const(0), int_t});
      auto out = eval_one_col({10, 20}, {true, true}, *expr);
      CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
            std::vector<std::int32_t>{100, 100});
    }

    // 4. Overflow in SELECTED THEN branch throws invalid_input_exception (unless wrapped in TRY)!
    {
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(
        {make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(15)),
         make_ovf_int()});
      auto expr = std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_ref_typed(0, int_t), int_t});
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);

      auto try_expr = make_unary(sirius::ast::unary_op::kind::op_try, std::move(expr));
      auto try_out  = eval_one_col({10, 20}, {true, true}, *try_expr);
      CHECK(try_out->view().column(0).null_count() == 1);
      CHECK(copy_valids_to_host(try_out->view().column(0)) == std::vector<bool>{true, false});
      CHECK(copy_column_to_host<std::int32_t>(try_out->view().column(0))[0] == 10);
    }

    // 5. Overflow in an evaluated WHEN condition before any match throws invalid_input_exception!
    {
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back({make_ovf_bool(), make_int_const(100)});
      auto expr = std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_int_const(0), int_t});
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *expr),
                        sirius::invalid_input_exception);
    }
  }

  SECTION("COALESCE: overflow in unreached fallback does not throw; selected overflow throws")
  {
    // 1. col0 is non-null on all rows: COALESCE(col0, col0 + INT_MAX) does NOT throw!
    {
      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(make_ref_typed(0, int_t));
      ch.push_back(make_ovf_int());
      auto expr = make_coalesce(std::move(ch), int_t);
      auto out  = eval_one_col({10, 20}, {true, true}, *expr);
      CHECK(copy_column_to_host<std::int32_t>(out->view().column(0)) ==
            std::vector<std::int32_t>{10, 20});
    }

    // 2. When child 0 is NULL on row 1 and child 1 overflows on row 1, throws!
    {
      auto batch = make_two_int32_batch_with_nulls(
        *space, {10, 99}, {true, false}, {0, int_max}, {true, true});
      auto ro = batch->to_read_only();
      auto tv = ro.get_data()->cast<gpu_table_representation>().get_table_view();

      std::vector<std::unique_ptr<ast_node>> add_args;
      add_args.push_back(make_ref_typed(1, int_t));
      add_args.push_back(make_int_const(10));
      auto ovf_col1 = make_func(sirius::function_id::add, std::move(add_args), int_t);

      std::vector<std::unique_ptr<ast_node>> ch;
      ch.push_back(make_ref_typed(0, int_t));
      ch.push_back(std::move(ovf_col1));
      auto expr = make_coalesce(std::move(ch), int_t);

      exp_executor exec(
        *expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      REQUIRE_THROWS_AS(exec.evaluate(tv), sirius::invalid_input_exception);

      // Wrapped in TRY -> row 0 is 10, row 1 becomes NULL!
      auto try_expr = make_unary(sirius::ast::unary_op::kind::op_try, std::move(expr));
      exp_executor try_exec(
        *try_expr, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      auto try_out = try_exec.evaluate(tv);
      CHECK(try_out->view().column(0).null_count() == 1);
      CHECK(copy_valids_to_host(try_out->view().column(0)) == std::vector<bool>{true, false});
      CHECK(copy_column_to_host<std::int32_t>(try_out->view().column(0))[0] == 10);
    }
  }

  SECTION("CASE WHEN with function_id::error throws when WHEN is true and succeeds when false/null")
  {
    auto make_error_case = [&]() {
      std::vector<sirius::ast::case_expr::when_then> cases;
      cases.push_back(
        {make_cmp(sirius::comparison_type::gt, make_ref_typed(0, int_t), make_int_const(50)),
         make_func(sirius::function_id::error, one(make_str_const("boom")), int_t)});
      return std::make_unique<ast_node>(
        sirius::ast::case_expr{std::move(cases), make_ref_typed(0, int_t), int_t});
    };

    // All rows have col0 <= 50 or NULL -> WHEN is never true -> succeeds!
    {
      auto expr = make_error_case();
      auto out  = eval_one_col({10, 50, 999}, {true, true, false}, *expr);
      CHECK(out->view().column(0).null_count() == 1);
      CHECK(copy_valids_to_host(out->view().column(0)) == std::vector<bool>{true, true, false});
      auto const vals = copy_column_to_host<std::int32_t>(out->view().column(0));
      CHECK(vals[0] == 10);
      CHECK(vals[1] == 50);
    }

    // One valid row has col0 = 60 > 50 -> the subquery produced more than one row, which is a
    // user-data error (DuckDB's InvalidInputException), not a Sirius invariant violation.
    {
      auto expr = make_error_case();
      REQUIRE_THROWS_AS(eval_one_col({10, 60, 20}, {true, true, true}, *expr),
                        sirius::invalid_input_exception);
    }
  }

  SECTION("IN and NOT IN three-valued SQL semantics with NULL in list and narrow-domain carrier")
  {
    // x IN (10, NULL):
    //   x = 10 -> TRUE
    //   x = 20 -> NULL
    //   x = NULL -> NULL
    {
      std::vector<std::unique_ptr<ast_node>> vals;
      vals.push_back(make_int_const(10));
      vals.push_back(make_null_const(int_t));
      auto in_expr = make_in(make_ref_typed(0, int_t), std::move(vals), /*negated=*/false);
      auto out     = eval_one_col({10, 20, 99}, {true, true, false}, *in_expr);
      CHECK(out->view().column(0).null_count() == 2);
      CHECK(copy_valids_to_host(out->view().column(0)) == std::vector<bool>{true, false, false});
      CHECK(copy_bool_column_to_host(out->view().column(0))[0] == 1U);
    }

    // x NOT IN (10, NULL):
    //   x = 10 -> FALSE
    //   x = 20 -> NULL
    //   x = NULL -> NULL
    {
      std::vector<std::unique_ptr<ast_node>> vals;
      vals.push_back(make_int_const(10));
      vals.push_back(make_null_const(int_t));
      auto not_in_expr = make_in(make_ref_typed(0, int_t), std::move(vals), /*negated=*/true);
      auto out         = eval_one_col({10, 20, 99}, {true, true, false}, *not_in_expr);
      CHECK(out->view().column(0).null_count() == 2);
      CHECK(copy_valids_to_host(out->view().column(0)) == std::vector<bool>{true, false, false});
      CHECK(copy_bool_column_to_host(out->view().column(0))[0] == 0U);
    }

    // x IN (10, col0 + INT_MAX) and x IN (col0 + INT_MAX, 10) throw even where the match 10
    //   decides the value: like DuckDB, an IN evaluates every list value that can overflow on
    //   every row, in a projection and in a filter alike.
    {
      std::vector<std::unique_ptr<ast_node>> vals1;
      vals1.push_back(make_int_const(10));
      vals1.push_back(make_ovf_int());
      auto in1 = make_in(make_ref_typed(0, int_t), std::move(vals1), /*negated=*/false);
      REQUIRE_THROWS_AS(eval_one_col({10, 10}, {true, true}, *in1),
                        sirius::invalid_input_exception);
      REQUIRE_THROWS_AS(select_one_col({10, 10}, {true, true}, *in1),
                        sirius::invalid_input_exception);

      std::vector<std::unique_ptr<ast_node>> vals2;
      vals2.push_back(make_ovf_int());
      vals2.push_back(make_int_const(10));
      auto in2 = make_in(make_ref_typed(0, int_t), std::move(vals2), /*negated=*/false);
      REQUIRE_THROWS_AS(eval_one_col({10, 10}, {true, true}, *in2),
                        sirius::invalid_input_exception);
      REQUIRE_THROWS_AS(eval_one_col({10, 20}, {true, true}, *in2),
                        sirius::invalid_input_exception);
    }

    // IN across DATE, TIMESTAMP, DECIMAL64, DOUBLE, and BOOL8 matching MATERIALIZE
    {
      auto const date_t  = logical_type::make(type_id::DATE);
      auto const ts_t    = logical_type::make(type_id::TIMESTAMP);
      auto const dec64_t = logical_type::make_decimal(18, 2);
      auto const dbl_t   = logical_type::make(type_id::DOUBLE);

      auto col_d = cudf::make_timestamp_column(cudf::data_type{cudf::type_id::TIMESTAMP_DAYS},
                                               3,
                                               cudf::mask_state::UNALLOCATED,
                                               stream,
                                               mr);
      std::vector<std::int32_t> d_v = {18000, 19000, 20000};
      REQUIRE(cudaMemcpy(col_d->mutable_view().data<std::int32_t>(),
                         d_v.data(),
                         3 * sizeof(std::int32_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);

      auto col_ts =
        cudf::make_timestamp_column(cudf::data_type{cudf::type_id::TIMESTAMP_MICROSECONDS},
                                    3,
                                    cudf::mask_state::UNALLOCATED,
                                    stream,
                                    mr);
      std::vector<std::int64_t> ts_v = {1000000LL, 2000000LL, 3000000LL};
      REQUIRE(cudaMemcpy(col_ts->mutable_view().data<std::int64_t>(),
                         ts_v.data(),
                         3 * sizeof(std::int64_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);

      auto col_dec = cudf::make_fixed_point_column(cudf::data_type{cudf::type_id::DECIMAL64, -2},
                                                   3,
                                                   cudf::mask_state::UNALLOCATED,
                                                   stream,
                                                   mr);
      std::vector<std::int64_t> dec_v = {125, 250, 500};
      REQUIRE(cudaMemcpy(col_dec->mutable_view().data<std::int64_t>(),
                         dec_v.data(),
                         3 * sizeof(std::int64_t),
                         cudaMemcpyHostToDevice) == cudaSuccess);

      auto col_dbl = cudf::make_numeric_column(
        cudf::data_type{cudf::type_id::FLOAT64}, 3, cudf::mask_state::UNALLOCATED, stream, mr);
      std::vector<double> dbl_v = {1.5, 2.5, 3.5};
      REQUIRE(cudaMemcpy(col_dbl->mutable_view().data<double>(),
                         dbl_v.data(),
                         3 * sizeof(double),
                         cudaMemcpyHostToDevice) == cudaSuccess);

      cudf::table_view multi_tv{{col_d->view(), col_ts->view(), col_dec->view(), col_dbl->view()}};

      duckdb::vector<std::unique_ptr<ast_node>> in_exprs;
      {
        std::vector<std::unique_ptr<ast_node>> v;
        v.push_back(make_date_const(18000));
        v.push_back(make_date_const(20000));
        in_exprs.push_back(make_in(make_ref_typed(0, date_t), std::move(v), false));
      }
      {
        std::vector<std::unique_ptr<ast_node>> v;
        v.push_back(std::make_unique<ast_node>(
          sirius::ast::constant{sirius::value{sirius::timestamp_us_value{2000000LL}}, ts_t}));
        in_exprs.push_back(make_in(make_ref_typed(1, ts_t), std::move(v), true));
      }
      {
        std::vector<std::unique_ptr<ast_node>> v;
        v.push_back(make_dec64_const(125, 18, 2));
        v.push_back(make_dec64_const(999, 18, 2));
        in_exprs.push_back(make_in(make_ref_typed(2, dec64_t), std::move(v), false));
      }
      {
        std::vector<std::unique_ptr<ast_node>> v;
        v.push_back(make_double_const(2.5));
        v.push_back(make_double_const(3.5));
        in_exprs.push_back(make_in(make_ref_typed(3, dbl_t), std::move(v), false));
      }

      exp_executor m_exec(
        in_exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::MATERIALIZE});
      exp_executor j_exec(
        in_exprs, mr, stream, sirius::expression_query_policy{exp_strategy_enum::NVRTC_JIT});
      auto m_out = m_exec.evaluate(multi_tv);
      auto j_out = j_exec.evaluate(multi_tv);
      for (cudf::size_type c = 0; c < 4; ++c) {
        CHECK(copy_bool_column_to_host(j_out->view().column(c)) ==
              copy_bool_column_to_host(m_out->view().column(c)));
      }
    }
  }
}
