/*
 * Copyright 2025, Sirius Contributors.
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

// sirius
#include "expression_evaluator/comparison_expression.hpp"

#include <expression/ast/node.hpp>
#include <expression_evaluator/expression_evaluator.hpp>

// cudf
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>

namespace sirius {
using evaluate_result = expression_evaluator::evaluate_result;

evaluate_result expression_evaluator::evaluate(sirius::ast::between const& alt,
                                               evaluation_mode mode)
{
  // Compressed materialization: BETWEEN over a narrowed reference with both bounds representable
  // in its carrier compares directly at the narrow width, skipping the restoration cast (see the
  // comparison specialization for the value-preservation argument).
  auto const narrow_carrier = narrow_domain_carrier(*alt.input, {alt.lower.get(), alt.upper.get()});
  if (narrow_carrier) { ++_narrow_domain_comparison_count; }

  auto const ast_op_count = alt.cudf_ast_op_count();

  auto const floating = floating_comparison(alt.input->return_type(), alt.lower->return_type()) ||
                        floating_comparison(alt.input->return_type(), alt.upper->return_type());
  if (floating || (is_cudf_ast_strategy(_policy.strategy) && joins_ast(ast_op_count, mode))) {
    auto input = evaluate_narrow_domain_operand(*alt.input, narrow_carrier, evaluation_mode::AST);
    D_ASSERT(!input.is_scalar());
    auto lower = evaluate_narrow_domain_operand(*alt.lower, narrow_carrier, evaluation_mode::AST);
    auto upper = evaluate_narrow_domain_operand(*alt.upper, narrow_carrier, evaluation_mode::AST);

    auto const& lower_expr =
      comparison_expression(_ast_tree,
                            alt.lower_inclusive ? comparison_type::ge : comparison_type::gt,
                            input.get_expr(),
                            lower.get_expr(),
                            floating);
    auto const& upper_expr =
      comparison_expression(_ast_tree,
                            alt.upper_inclusive ? comparison_type::le : comparison_type::lt,
                            input.get_expr(),
                            upper.get_expr(),
                            floating);
    // SQL BETWEEN is a three-valued conjunction: FALSE AND NULL is FALSE.
    auto const& between_expr = _ast_tree.emplace<cudf::ast::operation>(
      cudf::ast::ast_operator::NULL_LOGICAL_AND, lower_expr, upper_expr);

    //===----------1: AST Mode----------===//
    if (mode == evaluation_mode::AST) {
      return evaluate_result(compose(between_expr, {&input, &lower, &upper}));
    }

    //===----------2: MATERIALIZE Mode, evaluate node with AST----------===//
    auto result_column = evaluate_ast(between_expr);
    release_temporaries({&input, &lower, &upper});
    return evaluate_result(std::move(result_column));
  }

  //===----------3: MATERIALIZE Mode, evaluate node with unary/binary ops----------===//
  auto const lower_bin_op =
    alt.lower_inclusive ? cudf::binary_operator::GREATER_EQUAL : cudf::binary_operator::GREATER;
  auto const upper_bin_op =
    alt.upper_inclusive ? cudf::binary_operator::LESS_EQUAL : cudf::binary_operator::LESS;

  auto input =
    evaluate_narrow_domain_operand(*alt.input, narrow_carrier, evaluation_mode::MATERIALIZE);
  auto lower =
    evaluate_narrow_domain_operand(*alt.lower, narrow_carrier, evaluation_mode::MATERIALIZE);
  auto upper =
    evaluate_narrow_domain_operand(*alt.upper, narrow_carrier, evaluation_mode::MATERIALIZE);
  if (input.is_scalar()) {
    input = evaluate_result(cudf::make_column_from_scalar(
      input.get_scalar(), _input_table.num_rows(), _stream, cudf::memory_resources{_mr, _mr}));
  }
  // BETWEEN always returns BOOLEAN.
  auto const output_type = cudf::data_type{cudf::type_id::BOOL8};

  std::unique_ptr<cudf::column> lower_cmp;
  std::unique_ptr<cudf::column> upper_cmp;
  if (lower.is_scalar()) {
    lower_cmp = cudf::binary_operation(input.get_column_view(),
                                       lower.get_scalar(),
                                       lower_bin_op,
                                       output_type,
                                       _stream,
                                       cudf::memory_resources{_mr, _mr});
  } else {
    lower_cmp = cudf::binary_operation(input.get_column_view(),
                                       lower.get_column_view(),
                                       lower_bin_op,
                                       output_type,
                                       _stream,
                                       cudf::memory_resources{_mr, _mr});
  }
  if (upper.is_scalar()) {
    upper_cmp = cudf::binary_operation(input.get_column_view(),
                                       upper.get_scalar(),
                                       upper_bin_op,
                                       output_type,
                                       _stream,
                                       cudf::memory_resources{_mr, _mr});
  } else {
    upper_cmp = cudf::binary_operation(input.get_column_view(),
                                       upper.get_column_view(),
                                       upper_bin_op,
                                       output_type,
                                       _stream,
                                       cudf::memory_resources{_mr, _mr});
  }
  auto result_column = cudf::binary_operation(lower_cmp->view(),
                                              upper_cmp->view(),
                                              cudf::binary_operator::NULL_LOGICAL_AND,
                                              output_type,
                                              _stream,
                                              cudf::memory_resources{_mr, _mr});
  if (mode == evaluation_mode::AST) { return materialize_as_ast_column(std::move(result_column)); }
  return evaluate_result(std::move(result_column));
}

}  // namespace sirius
