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
#include "cudf/column_data_buffer.hpp"
#include "expression_evaluator/comparison_expression.hpp"

#include <expression/ast/node.hpp>
#include <expression/value.hpp>
#include <expression_evaluator/expression_evaluator.hpp>
#include <sirius/exception.hpp>

// duckdb
#include <duckdb/common/assert.hpp>

// cudf
#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/cudf_utils.hpp>  // IWYU pragma: keep
#include <cudf/fixed_point/fixed_point.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/search.hpp>
#include <cudf/unary.hpp>
#include <cudf/wrappers/timestamps.hpp>

// rmm
#include <rmm/device_uvector.hpp>

// standard library
#include <algorithm>
#include <string>

namespace {

// The non-NULL constants of an all-constant IN list; NULL entries are handled by the caller.
using in_list_values = std::vector<::sirius::ast::node const*>;

// Read a typed, non-NULL constant from one of the values in a sirius::ast::in_list.
template <typename T>
T const& get_const_payload(::sirius::ast::node const& n)
{
  auto const& c = n.get<::sirius::ast::constant>();
  return std::get<T>(c.payload);
}

template <typename T>
std::unique_ptr<cudf::column> execute_numeric_in_ast(in_list_values const& values,
                                                     const cudf::column_view& input_view,
                                                     rmm::device_async_resource_ref mr,
                                                     ::cuda::stream_ref stream)
{
  std::vector<T> children_vals;
  children_vals.reserve(values.size());
  for (auto const* v : values) {
    children_vals.push_back(get_const_payload<T>(*v));
  }
  rmm::device_uvector<T> children_vals_d(children_vals.size(), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(children_vals_d.data(),
                                children_vals.data(),
                                children_vals.size() * sizeof(T),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  cudf::column_view children_view(input_view.type(),
                                  static_cast<cudf::size_type>(children_vals.size()),
                                  children_vals_d.data(),
                                  nullptr,
                                  0,
                                  0);
  return cudf::contains(children_view, input_view, stream, cudf::memory_resources{mr, mr});
}

// For decimal (fixed_point) types. Reads the rep directly from sirius::decimal{32,64,128}.
template <typename DecimalT>
std::unique_ptr<cudf::column> execute_decimal_in_ast(in_list_values const& values,
                                                     const cudf::column_view& input_view,
                                                     rmm::device_async_resource_ref mr,
                                                     ::cuda::stream_ref stream)
{
  using Rep = typename DecimalT::rep;
  std::vector<Rep> children_vals;
  children_vals.reserve(values.size());
  for (auto const* v : values) {
    auto const& payload = v->get<::sirius::ast::constant>().payload;
    if constexpr (std::is_same_v<DecimalT, numeric::decimal32>) {
      children_vals.push_back(std::get<::sirius::decimal32>(payload).value);
    } else if constexpr (std::is_same_v<DecimalT, numeric::decimal64>) {
      children_vals.push_back(std::get<::sirius::decimal64>(payload).value);
    } else if constexpr (std::is_same_v<DecimalT, numeric::decimal128>) {
      children_vals.push_back(std::get<::sirius::decimal128>(payload).value);
    } else {
      static_assert(sizeof(DecimalT) == 0, "Unsupported decimal type");
    }
  }
  rmm::device_uvector<Rep> children_vals_d(children_vals.size(), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(children_vals_d.data(),
                                children_vals.data(),
                                children_vals.size() * sizeof(Rep),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  // input_view.type() carries the scale, so the haystack column matches the needle's type.
  cudf::column_view children_view(input_view.type(),
                                  static_cast<cudf::size_type>(children_vals.size()),
                                  children_vals_d.data(),
                                  nullptr,
                                  0,
                                  0);
  return cudf::contains(children_view, input_view, stream, cudf::memory_resources{mr, mr});
}

// For timestamp types. Pulls the underlying integral count out of the matching sirius wrapper.
template <typename CudfTimestampT>
std::unique_ptr<cudf::column> execute_timestamp_in_ast(in_list_values const& values,
                                                       const cudf::column_view& input_view,
                                                       rmm::device_async_resource_ref mr,
                                                       ::cuda::stream_ref stream)
{
  using Rep = typename CudfTimestampT::rep;
  std::vector<Rep> children_vals;
  children_vals.reserve(values.size());
  for (auto const* v : values) {
    auto const& payload = v->get<::sirius::ast::constant>().payload;
    if constexpr (std::is_same_v<CudfTimestampT, cudf::timestamp_D>) {
      children_vals.push_back(std::get<::sirius::date_value>(payload).days);
    } else if constexpr (std::is_same_v<CudfTimestampT, cudf::timestamp_s>) {
      children_vals.push_back(std::get<::sirius::timestamp_sec_value>(payload).value);
    } else if constexpr (std::is_same_v<CudfTimestampT, cudf::timestamp_ms>) {
      children_vals.push_back(std::get<::sirius::timestamp_ms_value>(payload).value);
    } else if constexpr (std::is_same_v<CudfTimestampT, cudf::timestamp_us>) {
      children_vals.push_back(std::get<::sirius::timestamp_us_value>(payload).value);
    } else if constexpr (std::is_same_v<CudfTimestampT, cudf::timestamp_ns>) {
      children_vals.push_back(std::get<::sirius::timestamp_ns_value>(payload).value);
    } else {
      static_assert(sizeof(CudfTimestampT) == 0, "Unsupported cudf timestamp type");
    }
  }
  rmm::device_uvector<Rep> children_vals_d(children_vals.size(), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(children_vals_d.data(),
                                children_vals.data(),
                                children_vals.size() * sizeof(Rep),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  cudf::column_view children_view(input_view.type(),
                                  static_cast<cudf::size_type>(children_vals.size()),
                                  children_vals_d.data(),
                                  nullptr,
                                  0,
                                  0);
  return cudf::contains(children_view, input_view, stream, cudf::memory_resources{mr, mr});
}

// BOOL8 has the cudf storage type uint8_t but the AST constant payload variant
// holds the value as `bool`. Use a separate helper that reads `bool` from the
// variant and uploads as uint8_t (matching the cudf BOOL8 storage convention).
std::unique_ptr<cudf::column> execute_bool_in_ast(in_list_values const& values,
                                                  const cudf::column_view& input_view,
                                                  rmm::device_async_resource_ref mr,
                                                  ::cuda::stream_ref stream)
{
  std::vector<uint8_t> children_vals;
  children_vals.reserve(values.size());
  for (auto const* v : values) {
    children_vals.push_back(get_const_payload<bool>(*v) ? uint8_t{1} : uint8_t{0});
  }
  rmm::device_uvector<uint8_t> children_vals_d(children_vals.size(), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(children_vals_d.data(),
                                children_vals.data(),
                                children_vals.size() * sizeof(uint8_t),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  cudf::column_view children_view(input_view.type(),
                                  static_cast<cudf::size_type>(children_vals.size()),
                                  children_vals_d.data(),
                                  nullptr,
                                  0,
                                  0);
  return cudf::contains(children_view, input_view, stream, cudf::memory_resources{mr, mr});
}

std::unique_ptr<cudf::column> execute_string_in_ast(in_list_values const& values,
                                                    const cudf::column_view& input_view,
                                                    rmm::device_async_resource_ref mr,
                                                    ::cuda::stream_ref stream)
{
  auto const num_strings = static_cast<cudf::size_type>(values.size());
  auto const num_offsets = num_strings + 1;

  std::vector<char> chars;
  std::vector<cudf::size_type> offsets;
  cudf::size_type offset = 0;
  for (auto const* v : values) {
    auto const& child_string = get_const_payload<std::string>(*v);
    chars.insert(chars.end(), child_string.begin(), child_string.end());
    offsets.push_back(offset);
    offset += static_cast<cudf::size_type>(child_string.size());
  }
  offsets.push_back(offset);

  auto chars_buffer   = sirius::make_column_data_buffer(offset, stream, mr);
  auto offsets_buffer = sirius::make_column_data_buffer(
    static_cast<std::size_t>(num_offsets) * sizeof(cudf::size_type), stream, mr);
  CUDF_CUDA_TRY(cudaMemcpyAsync(chars_buffer.data(),
                                chars.data(),
                                chars.size() * sizeof(char),
                                cudaMemcpyHostToDevice,
                                stream.get()));
  CUDF_CUDA_TRY(cudaMemcpyAsync(offsets_buffer.data(),
                                offsets.data(),
                                offsets.size() * sizeof(cudf::size_type),
                                cudaMemcpyHostToDevice,
                                stream.get()));

  auto offsets_col = std::make_unique<cudf::column>(
    cudf::data_type(cudf::type_id::INT32),
    num_offsets,
    std::move(offsets_buffer),
    cudf::create_null_mask(
      0, cudf::mask_state::UNALLOCATED, stream, cudf::memory_resources{mr, mr}),
    0);
  std::vector<std::unique_ptr<cudf::column>> children;
  children.push_back(std::move(offsets_col));
  auto in_strings_col = std::make_unique<cudf::column>(
    cudf::data_type{cudf::type_id::STRING},
    num_strings,
    std::move(chars_buffer),
    cudf::create_null_mask(
      0, cudf::mask_state::UNALLOCATED, stream, cudf::memory_resources{mr, mr}),
    0,
    std::move(children));

  return cudf::contains(in_strings_col->view(), input_view, stream, cudf::memory_resources{mr, mr});
}

}  // namespace

namespace sirius {
using evaluate_result = expression_evaluator::evaluate_result;

//===----------------------------------------------------------------------===//
// unary_op
//===----------------------------------------------------------------------===//

evaluate_result expression_evaluator::evaluate(sirius::ast::unary_op const& alt,
                                               evaluation_mode mode)
{
  if (alt.op == sirius::ast::unary_op::kind::op_try) {
    throw not_implemented_exception(
      "[expression_evaluator] evaluate called on an unsupported TRY operator expression.");
  }

  auto const ast_op_count = alt.cudf_ast_op_count();

  if (is_cudf_ast_strategy(_policy.strategy) && joins_ast(ast_op_count, mode)) {
    auto child        = evaluate(*alt.child, evaluation_mode::AST);
    auto build_output = [&](expr_ref const& produced) -> evaluate_result {
      return evaluate_result(compose(produced, {&child}));
    };

    evaluate_result output = [&]() -> evaluate_result {
      switch (alt.op) {
        case sirius::ast::unary_op::kind::op_not: {
          auto const& not_expr =
            _ast_tree.emplace<cudf::ast::operation>(cudf::ast::ast_operator::NOT, child.get_expr());
          return build_output(not_expr);
        }
        case sirius::ast::unary_op::kind::op_is_null: {
          auto const& is_null_expr = _ast_tree.emplace<cudf::ast::operation>(
            cudf::ast::ast_operator::IS_NULL, child.get_expr());
          return build_output(is_null_expr);
        }
        case sirius::ast::unary_op::kind::op_is_not_null: {
          auto const& is_null_expr = _ast_tree.emplace<cudf::ast::operation>(
            cudf::ast::ast_operator::IS_NULL, child.get_expr());
          auto const& not_expr =
            _ast_tree.emplace<cudf::ast::operation>(cudf::ast::ast_operator::NOT, is_null_expr);
          return build_output(not_expr);
        }
        default:
          throw internal_exception(
            "[expression_evaluator] AST mode with unknown/unsupported unary_op kind: {}",
            static_cast<int>(alt.op));
      }
    }();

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
  if (mode == evaluation_mode::AST) {
    auto result = evaluate(alt, evaluation_mode::MATERIALIZE);
    if (!result.is_owned_column()) {
      throw internal_exception(
        "[expression_evaluator:operator]: Expected an owned column after executing operator "
        "expression.");
    }
    return materialize_as_ast_column(result.release_column());
  }

  auto child = evaluate_as_column(*alt.child);
  switch (alt.op) {
    case sirius::ast::unary_op::kind::op_not:
      return evaluate_result(cudf::unary_operation(child.get_column_view(),
                                                   cudf::unary_operator::NOT,
                                                   _stream,
                                                   cudf::memory_resources{_mr, _mr}));
    case sirius::ast::unary_op::kind::op_is_null:
      return evaluate_result(
        cudf::is_null(child.get_column_view(), _stream, cudf::memory_resources{_mr, _mr}));
    case sirius::ast::unary_op::kind::op_is_not_null: {
      auto is_null_result =
        cudf::is_null(child.get_column_view(), _stream, cudf::memory_resources{_mr, _mr});
      return evaluate_result(cudf::unary_operation(is_null_result->view(),
                                                   cudf::unary_operator::NOT,
                                                   _stream,
                                                   cudf::memory_resources{_mr, _mr}));
    }
    default:
      throw internal_exception(
        "[expression_evaluator] evaluate called on an operator expression with "
        "unknown/unsupported unary_op kind: {}",
        static_cast<int>(alt.op));
  }
}

//===----------------------------------------------------------------------===//
// in_list
//===----------------------------------------------------------------------===//

evaluate_result expression_evaluator::evaluate(sirius::ast::in_list const& alt,
                                               evaluation_mode mode)
{
  if (alt.values.empty()) {
    throw invalid_input_exception(
      "[expression_evaluator:in_list] in_list has no values — malformed AST.");
  }
  auto const ast_op_count = alt.cudf_ast_op_count();

  auto const all_constants = std::all_of(alt.values.begin(), alt.values.end(), [](auto const& v) {
    return v && v->template holds<sirius::ast::constant>();
  });
  // cuDF contains treats NaNs and signed zeros as equal, as DuckDB does. MATERIALIZE always uses
  // its constant-list lookup; the AST strategies use it only for long lists, keeping short ones
  // fused into the enclosing AST. The path below also handles NULL list entries and NOT IN.
  // Nonconstant floating lists still need the NaN-aware comparison chain under every strategy.
  auto const constant_lookup = all_constants && (!is_cudf_ast_strategy(_policy.strategy) ||
                                                 alt.values.size() > max_ast_in_list_size);
  auto const floating = floating_comparison(alt.probe->return_type(), alt.probe->return_type());
  if (!constant_lookup &&
      (floating || (is_cudf_ast_strategy(_policy.strategy) && joins_ast(ast_op_count, mode)))) {
    D_ASSERT(!alt.values.empty());

    // `x IN (a, b)` is `x = a OR x = b` under Kleene logic, so a match stays TRUE when another
    // comparison is NULL (e.g. a NULL list entry). NOT IN negates that result.
    auto test                = evaluate(*alt.probe, evaluation_mode::AST);
    auto comparator          = evaluate(*alt.values[0], evaluation_mode::AST);
    expr_ref comparison_expr = comparison_expression(
      _ast_tree, comparison_type::equal, test.get_expr(), comparator.get_expr(), floating);
    auto output = evaluate_result(compose(comparison_expr, {&test, &comparator}));

    for (std::size_t value_idx = 1; value_idx < alt.values.size(); ++value_idx) {
      auto next_comparator          = evaluate(*alt.values[value_idx], evaluation_mode::AST);
      expr_ref next_comparison_expr = comparison_expression(
        _ast_tree, comparison_type::equal, test.get_expr(), next_comparator.get_expr(), floating);
      comparison_expr = _ast_tree.emplace<cudf::ast::operation>(
        cudf::ast::ast_operator::NULL_LOGICAL_OR, comparison_expr, next_comparison_expr);
      output = evaluate_result(compose(comparison_expr, {&output, &next_comparator}));
    }

    if (!alt.negated) {
      // produce IN result (positive)
      if (mode == evaluation_mode::AST) { return output; }
      auto result_column = evaluate_ast(output.get_expr());
      release_temporaries({&output});
      return evaluate_result(std::move(result_column));
    }
    auto const& not_expr =
      _ast_tree.emplace<cudf::ast::operation>(cudf::ast::ast_operator::NOT, comparison_expr);
    auto not_output = evaluate_result(compose(not_expr, {&output}));

    if (mode == evaluation_mode::AST) {
      //===----------1: AST Mode----------===//
      return not_output;
    }

    //===----------2: MATERIALIZE Mode, evaluate node with AST----------===//
    auto result_column = evaluate_ast(not_output.get_expr());
    release_temporaries({&not_output});
    return evaluate_result(std::move(result_column));
  }

  //===----------3: MATERIALIZE Mode, evaluate node with unary/binary ops----------===//
  if (mode == evaluation_mode::AST) {
    auto result = evaluate(alt, evaluation_mode::MATERIALIZE);
    if (!result.is_owned_column()) {
      throw internal_exception(
        "[expression_evaluator:operator]: Expected an owned column after executing operator "
        "expression.");
    }
    return materialize_as_ast_column(result.release_column());
  }

  D_ASSERT(!alt.values.empty());
  auto test = evaluate_as_column(*alt.probe);

  auto const output_type      = cudf::data_type{cudf::type_id::BOOL8};
  auto const negate_if_needed = [&](std::unique_ptr<cudf::column> in_result) {
    if (!alt.negated) { return evaluate_result(std::move(in_result)); }
    return evaluate_result(cudf::unary_operation(
      in_result->view(), cudf::unary_operator::NOT, _stream, cudf::memory_resources{_mr, _mr}));
  };

  if (all_constants) {
    // A NULL entry never matches, but it turns every non-match into NULL instead of FALSE.
    in_list_values haystack;
    haystack.reserve(alt.values.size());
    bool has_null_value = false;
    for (auto const& v : alt.values) {
      if (std::holds_alternative<sirius::null_value>(v->get<sirius::ast::constant>().payload)) {
        has_null_value = true;
      } else {
        haystack.push_back(v.get());
      }
    }

    if (haystack.empty()) {
      // All entries are NULL, so IN and NOT IN are both NULL on every row.
      return evaluate_result(cudf::make_numeric_column(output_type,
                                                       test.get_column_view().size(),
                                                       cudf::mask_state::ALL_NULL,
                                                       _stream,
                                                       cudf::memory_resources{_mr, _mr}));
    }

    std::unique_ptr<cudf::column> contains_column;
    switch (test.get_column_view().type().id()) {
      case cudf::type_id::INT8:
        contains_column =
          execute_numeric_in_ast<int8_t>(haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::INT16:
        contains_column =
          execute_numeric_in_ast<int16_t>(haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::INT32:
        contains_column =
          execute_numeric_in_ast<int32_t>(haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::INT64:
        contains_column =
          execute_numeric_in_ast<int64_t>(haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::UINT8:
        contains_column =
          execute_numeric_in_ast<uint8_t>(haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::UINT16:
        contains_column =
          execute_numeric_in_ast<uint16_t>(haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::UINT32:
        contains_column =
          execute_numeric_in_ast<uint32_t>(haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::UINT64:
        contains_column =
          execute_numeric_in_ast<uint64_t>(haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::FLOAT32:
        contains_column =
          execute_numeric_in_ast<float>(haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::FLOAT64:
        contains_column =
          execute_numeric_in_ast<double>(haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::BOOL8:
        contains_column = execute_bool_in_ast(haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::DECIMAL32:
        contains_column = execute_decimal_in_ast<numeric::decimal32>(
          haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::DECIMAL64:
        contains_column = execute_decimal_in_ast<numeric::decimal64>(
          haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::DECIMAL128:
        contains_column = execute_decimal_in_ast<numeric::decimal128>(
          haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::TIMESTAMP_DAYS:
        contains_column = execute_timestamp_in_ast<cudf::timestamp_D>(
          haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::TIMESTAMP_SECONDS:
        contains_column = execute_timestamp_in_ast<cudf::timestamp_s>(
          haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::TIMESTAMP_MILLISECONDS:
        contains_column = execute_timestamp_in_ast<cudf::timestamp_ms>(
          haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::TIMESTAMP_MICROSECONDS:
        contains_column = execute_timestamp_in_ast<cudf::timestamp_us>(
          haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::TIMESTAMP_NANOSECONDS:
        contains_column = execute_timestamp_in_ast<cudf::timestamp_ns>(
          haystack, test.get_column_view(), _mr, _stream);
        break;
      case cudf::type_id::STRING:
        contains_column = execute_string_in_ast(haystack, test.get_column_view(), _mr, _stream);
        break;
      default:
        throw not_implemented_exception(
          "[expression_evaluator] evaluate IN called with unsupported scalar haystack type {}",
          static_cast<int>(test.get_column_view().type().id()));
    }
    if (has_null_value) {
      cudf::numeric_scalar<bool> const null_bool(
        false, /*is_valid=*/false, _stream, cudf::memory_resources{_mr, _mr});
      contains_column = cudf::binary_operation(contains_column->view(),
                                               null_bool,
                                               cudf::binary_operator::NULL_LOGICAL_OR,
                                               output_type,
                                               _stream,
                                               cudf::memory_resources{_mr, _mr});
    }
    return negate_if_needed(std::move(contains_column));
  }

  // Some haystack referent is not a constant — fall back to a Kleene OR of EQUAL comparisons.
  // Constant entries (including NULL) evaluate to scalars.
  auto const equals = [&](evaluate_result const& comparator) {
    if (comparator.is_scalar()) {
      return cudf::binary_operation(test.get_column_view(),
                                    comparator.get_scalar(),
                                    cudf::binary_operator::EQUAL,
                                    output_type,
                                    _stream,
                                    cudf::memory_resources{_mr, _mr});
    }
    return cudf::binary_operation(test.get_column_view(),
                                  comparator.get_column_view(),
                                  cudf::binary_operator::EQUAL,
                                  output_type,
                                  _stream,
                                  cudf::memory_resources{_mr, _mr});
  };
  auto output = equals(evaluate(*alt.values[0], evaluation_mode::MATERIALIZE));
  for (std::size_t value_idx = 1; value_idx < alt.values.size(); ++value_idx) {
    auto next_eq_column = equals(evaluate(*alt.values[value_idx], evaluation_mode::MATERIALIZE));
    output              = cudf::binary_operation(output->view(),
                                    next_eq_column->view(),
                                    cudf::binary_operator::NULL_LOGICAL_OR,
                                    output_type,
                                    _stream,
                                    cudf::memory_resources{_mr, _mr});
  }
  return negate_if_needed(std::move(output));
}

//===----------------------------------------------------------------------===//
// coalesce — always materializes; no AST representation.
//===----------------------------------------------------------------------===//

evaluate_result expression_evaluator::evaluate(sirius::ast::coalesce const& alt,
                                               evaluation_mode mode)
{
  D_ASSERT(alt.children.size() > 1);

  auto current_result = with_selective_retry([&] { return evaluate_coalesce_eagerly(alt); },
                                             [&] { return evaluate_coalesce_selectively(alt); });

  if (mode == evaluation_mode::AST) {
    // A null-free reference short-circuits as a borrowed view; copy it so the temp column owns it.
    // TODO: Avoid this copy: https://github.com/sirius-db/sirius/issues/2305.
    return materialize_as_ast_column(to_owned_column(std::move(current_result)));
  }
  return current_result;
}

evaluate_result expression_evaluator::evaluate_coalesce_eagerly(sirius::ast::coalesce const& alt)
{
  auto current_result = evaluate(*alt.children[0], evaluation_mode::MATERIALIZE);
  if (current_result.is_scalar()) {
    current_result =
      evaluate_result(cudf::make_column_from_scalar(current_result.get_scalar(),
                                                    _input_table.num_rows(),
                                                    _stream,
                                                    cudf::memory_resources{_mr, _mr}));
  }

  for (std::size_t child_idx = 1; child_idx < alt.children.size(); ++child_idx) {
    // Short-circuit if the null_count is zero
    if (!current_result.get_column_view().has_nulls()) { break; }
    auto [replacement, poison] = evaluate_guarded(*alt.children[child_idx]);
    // DuckDB evaluates this child only on the rows whose earlier children are all NULL.
    deliver_poison(select_poison(current_result, nvrtc::row_test::is_null, std::move(poison), {}));
    if (replacement.is_scalar()) {
      current_result = evaluate_result(cudf::replace_nulls(current_result.get_column_view(),
                                                           replacement.get_scalar(),
                                                           _stream,
                                                           cudf::memory_resources{_mr, _mr}));
    } else {
      current_result = evaluate_result(cudf::replace_nulls(current_result.get_column_view(),
                                                           replacement.get_column_view(),
                                                           _stream,
                                                           cudf::memory_resources{_mr, _mr}));
    }
  }
  return current_result;
}

std::unique_ptr<cudf::column> expression_evaluator::evaluate_coalesce_selectively(
  sirius::ast::coalesce const& alt)
{
  // DuckDB semantics: each argument sees only the rows that every earlier argument left NULL.
  auto const type = require_cudf_type(alt.return_type());
  auto result     = evaluate_on_selected_rows(*alt.children[0], nullptr, type);
  for (std::size_t child_idx = 1; child_idx < alt.children.size() && result->has_nulls();
       ++child_idx) {
    auto const missing = cudf::is_null(result->view(), _stream, cudf::memory_resources{_mr, _mr});
    auto const rows    = missing->view();
    auto replacement   = evaluate_on_selected_rows(*alt.children[child_idx], &rows, type);
    if (!replacement) { break; }
    result = scatter_selected(replacement->view(), result->view(), rows);
  }
  return result;
}

}  // namespace sirius
