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
#include <expression_evaluator/expression_evaluator.hpp>
#include <sirius/exception.hpp>

// duckdb

// cudf
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>

// standard library
#include <exception>
#include <vector>

namespace sirius {
using evaluate_result = expression_evaluator::evaluate_result;

namespace {

cudf::ast::ast_operator conjunction_op_to_ast(sirius::ast::conjunction::kind op)
{
  // SQL AND/OR use Kleene three-valued logic (e.g. TRUE OR NULL = TRUE), so use
  // cuDF's NULL_LOGICAL_* operators rather than the null-propagating LOGICAL_*.
  switch (op) {
    case sirius::ast::conjunction::kind::op_and: return cudf::ast::ast_operator::NULL_LOGICAL_AND;
    case sirius::ast::conjunction::kind::op_or: return cudf::ast::ast_operator::NULL_LOGICAL_OR;
    default:
      throw invalid_input_exception(
        "[expression_evaluator:conjunction] unrecognized conjunction type {}",
        static_cast<int>(op));
  }
}

cudf::binary_operator conjunction_op_to_binary(sirius::ast::conjunction::kind op)
{
  // Kleene three-valued logic (SQL semantics); see conjunction_op_to_ast.
  switch (op) {
    case sirius::ast::conjunction::kind::op_and: return cudf::binary_operator::NULL_LOGICAL_AND;
    case sirius::ast::conjunction::kind::op_or: return cudf::binary_operator::NULL_LOGICAL_OR;
    default:
      throw invalid_input_exception(
        "[expression_evaluator:conjunction] unrecognized conjunction type {}",
        static_cast<int>(op));
  }
}

// Consecutive ANDs belong to one scan filter set. Stop at OR so its operands keep their order.
void collect_scan_filters(sirius::ast::conjunction const& filters,
                          std::vector<sirius::ast::node const*>& waiting)
{
  for (auto const& filter : filters.children) {
    if (filter->holds<sirius::ast::conjunction>()) {
      auto const& nested = filter->get<sirius::ast::conjunction>();
      if (nested.op == sirius::ast::conjunction::kind::op_and && !nested.children.empty()) {
        collect_scan_filters(nested, waiting);
        continue;
      }
    }
    waiting.push_back(filter.get());
  }
}

}  // namespace

evaluate_result expression_evaluator::evaluate(sirius::ast::conjunction const& alt,
                                               evaluation_mode mode,
                                               nvrtc::operand_position position)
{
  if (alt.children.empty()) {
    throw invalid_input_exception(
      "[expression_evaluator:conjunction] conjunction has no children — malformed AST.");
  }
  auto const ast_op_count = alt.cudf_ast_op_count();

  if (is_cudf_ast_strategy(_policy.strategy) && joins_ast(ast_op_count, mode)) {
    auto const ast_op = conjunction_op_to_ast(alt.op);

    auto output = evaluate(*alt.children[0], evaluation_mode::AST);

    for (std::size_t i = 1; i < alt.children.size(); ++i) {
      auto child = evaluate(*alt.children[i], evaluation_mode::AST);
      auto const& output_expr =
        _ast_tree.emplace<cudf::ast::operation>(ast_op, output.get_expr(), child.get_expr());
      output = evaluate_result(compose(output_expr, {&output, &child}));
    }

    if (mode == evaluation_mode::AST) {
      //===----------1: AST Mode----------===//
      return output;
    }
    //===----------2: MATERIALIZE Mode, evaluate node with AST----------===//
    auto result_column = evaluate_ast(output.get_expr());

    release_temporaries({&output});
    return evaluate_result(std::move(result_column));
  }

  //===----------3: MATERIALIZE Mode, evaluate node with unary/binary ops----------===//
  if (position == nvrtc::operand_position::filter_set) { return evaluate_filter_set(alt); }

  // As a value, DuckDB evaluates every operand on every row. In a condition, its `Select` runs a
  // later AND operand only on the rows still TRUE and a later OR operand only on the rows not yet
  // TRUE: the operand is evaluated here over all rows in a Poison Scope of its own, and keeps its
  // Overflow Poison only on the rows DuckDB runs it for.
  bool const in_condition           = position == nvrtc::operand_position::condition;
  bool const is_and                 = alt.op == sirius::ast::conjunction::kind::op_and;
  auto const evaluate_later_operand = [&](sirius::ast::node const& operand,
                                          evaluate_result const& earlier) {
    if (!in_condition) { return evaluate(operand, evaluation_mode::MATERIALIZE); }
    auto [value, poison] = evaluate_guarded(operand, position);
    deliver_poison(is_and
                     ? select_poison(earlier, nvrtc::row_test::is_true, std::move(poison), {})
                     : select_poison(earlier, nvrtc::row_test::is_true, {}, std::move(poison)));
    return std::move(value);
  };

  // Resolve the children incrementally into the output. Scalar children survive constant folding
  // when they can't decide the result, e.g. `x OR NULL`.
  auto output = evaluate(*alt.children[0], evaluation_mode::MATERIALIZE, position);
  for (std::size_t i = 1; i < alt.children.size(); ++i) {
    auto child = evaluate_later_operand(*alt.children[i], output);
    output     = combine_operands(std::move(output), std::move(child), alt.op);
  }
  return output;
}

evaluate_result expression_evaluator::evaluate_filter_set(sirius::ast::conjunction const& alt)
{
  // DuckDB runs the filters separately in an order of its own, so none of them is the earlier one:
  // a filter keeps its Overflow Poison on the rows that every other filter passes or poisons. A
  // poisoned row therefore counts as TRUE in its own filter, and the united poison survives where
  // the AND of the filters is TRUE.
  nvrtc::poison_mask poison;
  std::optional<evaluate_result> output;
  for (auto const& operand : alt.children) {
    auto [value, operand_poison] = evaluate_guarded(*operand, nvrtc::operand_position::filter_set);
    if (!operand_poison.empty()) {
      // The value of a poisoned row is unspecified.
      auto const rows =
        value.is_scalar()
          ? cudf::make_column_from_scalar(value.get_scalar(), _input_table.num_rows(), _stream, _mr)
          : nullptr;
      value = evaluate_result(operand_poison.true_where_poisoned(
        rows ? rows->view() : value.get_column_view(), _stream, _mr));
      poison.merge(std::move(operand_poison), _stream, _mr);
    }
    output =
      output ? combine_operands(std::move(*output), std::move(value), alt.op) : std::move(value);
  }
  deliver_poison(select_poison(*output, nvrtc::row_test::is_true, std::move(poison), {}));
  return std::move(*output);
}

evaluate_result expression_evaluator::combine_operands(evaluate_result output,
                                                       evaluate_result child,
                                                       sirius::ast::conjunction::kind op)
{
  auto const binary_op = conjunction_op_to_binary(op);
  // Conjunction ops always return BOOLEAN.
  auto const output_type = cudf::data_type{cudf::type_id::BOOL8};
  if (output.is_scalar() && child.is_scalar()) {
    output = evaluate_result(
      cudf::make_column_from_scalar(output.get_scalar(), _input_table.num_rows(), _stream, _mr));
  }
  std::unique_ptr<cudf::column> output_column;
  if (output.is_scalar()) {
    output_column = cudf::binary_operation(
      output.get_scalar(), child.get_column_view(), binary_op, output_type, _stream, _mr);
  } else if (child.is_scalar()) {
    output_column = cudf::binary_operation(
      output.get_column_view(), child.get_scalar(), binary_op, output_type, _stream, _mr);
  } else {
    output_column = cudf::binary_operation(
      output.get_column_view(), child.get_column_view(), binary_op, output_type, _stream, _mr);
  }
  return evaluate_result(std::move(output_column));
}

evaluate_result expression_evaluator::evaluate_predicate(sirius::ast::node const& expr)
{
  if (!expr.holds<sirius::ast::conjunction>()) {
    return evaluate(expr, evaluation_mode::MATERIALIZE, nvrtc::operand_position::condition);
  }
  auto const& alt = expr.get<sirius::ast::conjunction>();
  return with_selective_retry(
    [&] { return evaluate(alt, evaluation_mode::MATERIALIZE, nvrtc::operand_position::condition); },
    [&] { return evaluate_conjunction_selectively(alt); });
}

evaluate_result expression_evaluator::evaluate_filter_set_predicate(sirius::ast::node const& expr)
{
  auto const eager = [&] {
    return evaluate(expr, evaluation_mode::MATERIALIZE, nvrtc::operand_position::filter_set);
  };
  if (!expr.holds<sirius::ast::conjunction>()) { return eager(); }
  // Only an AND joins the filters of a Filter Set; an OR is one filter, which DuckDB runs with
  // `Select`.
  auto const& alt   = expr.get<sirius::ast::conjunction>();
  bool const is_set = alt.op == sirius::ast::conjunction::kind::op_and;
  return with_selective_retry(eager, [&] {
    return is_set ? evaluate_filter_set_selectively(alt) : evaluate_conjunction_selectively(alt);
  });
}

std::unique_ptr<cudf::column> expression_evaluator::evaluate_filter_set_selectively(
  sirius::ast::conjunction const& alt)
{
  // DuckDB runs the filters one after another, each as a predicate on the rows the earlier ones
  // kept, in an order the plan does not show. This looks for an order in which no filter raises:
  // a filter that raises on the rows kept so far waits until the others have narrowed them. When
  // every filter still waiting raises, DuckDB raises in every order too.
  std::vector<sirius::ast::node const*> waiting;
  waiting.reserve(alt.children.size());
  collect_scan_filters(alt, waiting);
  // The rows every filter that ran kept, a null-free BOOL8 column over all input rows; empty
  // while that is every row.
  std::unique_ptr<cudf::column> kept;
  while (!waiting.empty()) {
    std::vector<sirius::ast::node const*> raised;
    std::exception_ptr first_error;
    for (auto const* filter : waiting) {
      std::unique_ptr<cudf::column> passed;
      auto const error =
        row_dependent_error([&] { passed = evaluate_mask_on_selected_rows(*filter, kept.get()); });
      if (error) {
        if (!first_error) { first_error = error; }
        raised.push_back(filter);
        continue;
      }
      // No row is left, so DuckDB runs no further filter.
      if (!passed) { return kept; }
      kept = std::move(passed);
    }
    if (raised.size() == waiting.size()) { std::rethrow_exception(first_error); }
    waiting = std::move(raised);
  }
  if (!kept) {
    throw invalid_input_exception(
      "[expression_evaluator:conjunction] conjunction has no children — malformed AST.");
  }
  return kept;
}

std::unique_ptr<cudf::column> expression_evaluator::evaluate_conjunction_selectively(
  sirius::ast::conjunction const& alt)
{
  // DuckDB's Select: AND evaluates each operand on the rows that every earlier operand passed, and
  // OR on the rows that none passed, where NULL does not pass. Every mask below is a null-free
  // BOOL8 column over all input rows.
  auto const num_rows  = _input_table.num_rows();
  auto const condition = cudf::data_type{cudf::type_id::BOOL8};
  if (num_rows == 0) { return cudf::make_empty_column(condition); }
  bool const is_and = alt.op == sirius::ast::conjunction::kind::op_and;

  // The rows the next operand evaluates; empty while that is every row.
  std::unique_ptr<cudf::column> pending;
  // OR: the rows an operand passed.
  std::unique_ptr<cudf::column> passed;
  for (auto const& child : alt.children) {
    auto outcome = evaluate_mask_on_selected_rows(*child, pending.get());
    // Every row is decided, so no later operand is evaluated.
    if (!outcome) { break; }

    if (is_and) {
      pending = std::move(outcome);
      continue;
    }
    pending = undecided_rows(pending.get(), outcome->view());
    passed  = passed ? cudf::binary_operation(passed->view(),
                                             outcome->view(),
                                             cudf::binary_operator::LOGICAL_OR,
                                             condition,
                                             _stream,
                                             _mr)
                     : std::move(outcome);
  }
  auto result = is_and ? std::move(pending) : std::move(passed);
  if (!result) {
    throw invalid_input_exception(
      "[expression_evaluator:conjunction] conjunction has no children — malformed AST.");
  }
  return result;
}

}  // namespace sirius
