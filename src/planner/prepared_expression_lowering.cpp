// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "planner/prepared_expression_lowering.hpp"

#include "c_api/engine_type.hpp"
#include "c_api/plan_internal.hpp"
#include "expression/ast/node.hpp"
#include "sirius/exception.hpp"

#include <array>
#include <type_traits>
#include <utility>

namespace sirius::planner {
namespace {

comparison_type lower_comparison(sirius_comparison operation)
{
  switch (operation) {
    case SIRIUS_COMPARISON_EQUAL: return comparison_type::equal;
    case SIRIUS_COMPARISON_NOT_EQUAL: return comparison_type::not_equal;
    case SIRIUS_COMPARISON_LESS: return comparison_type::lt;
    case SIRIUS_COMPARISON_LESS_EQUAL: return comparison_type::le;
    case SIRIUS_COMPARISON_GREATER: return comparison_type::gt;
    case SIRIUS_COMPARISON_GREATER_EQUAL: return comparison_type::ge;
  }
  throw not_implemented_exception("Unsupported plan comparison {}", operation);
}

void consume_nodes(std::size_t& remaining, std::size_t count = 1)
{
  if (count > remaining)
    throw not_implemented_exception("Plan expressions expand to more than {} nodes",
                                    c_api::plan::max_expanded_nodes);
  remaining -= count;
}

std::unique_ptr<ast::node> lower_expression(const sirius_expression& expression,
                                            std::size_t& remaining)
{
  consume_nodes(remaining);
  const auto type = c_api::engine_type(expression.type);
  return std::visit(
    [&]<typename T>(const T& value) -> std::unique_ptr<ast::node> {
      if constexpr (std::is_same_v<T, c_api::plan::column>) {
        if (!std::in_range<uint32_t>(value.index)) {
          throw not_implemented_exception("Prepared column index is too large to lower");
        }
        return std::make_unique<ast::node>(
          ast::reference{static_cast<uint32_t>(value.index), type});
      } else if constexpr (std::is_same_v<T, c_api::plan::comparison>) {
        return std::make_unique<ast::node>(
          ast::comparison{lower_comparison(value.operation),
                          lower_expression(*value.left, remaining),
                          lower_expression(*value.right, remaining)});
      } else if constexpr (std::is_same_v<T, c_api::plan::cast>) {
        return std::make_unique<ast::node>(
          ast::cast{lower_expression(*value.input, remaining), type});
      } else if constexpr (std::is_same_v<T, c_api::plan::null_literal>) {
        return std::make_unique<ast::node>(ast::constant{null_value{}, type});
      } else if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, int32_t> ||
                           std::is_same_v<T, float> || std::is_same_v<T, double> ||
                           std::is_same_v<T, bool>) {
        return std::make_unique<ast::node>(ast::constant{value, type});
      } else if constexpr (std::is_same_v<T, std::string>) {
        return std::make_unique<ast::node>(ast::constant{value, type});
      } else if constexpr (std::is_same_v<T, c_api::plan::date>) {
        return std::make_unique<ast::node>(ast::constant{date_value{value.days}, type});
      } else if constexpr (std::is_same_v<T, c_api::plan::logical>) {
        ast::conjunction result;
        result.op = value.operation == SIRIUS_LOGICAL_AND ? ast::conjunction::kind::op_and
                                                          : ast::conjunction::kind::op_or;
        for (const auto& child : value.operands)
          result.children.push_back(lower_expression(*child, remaining));
        return std::make_unique<ast::node>(std::move(result));
      } else if constexpr (std::is_same_v<T, c_api::plan::binary>) {
        constexpr std::array functions{
          function_id::add, function_id::sub, function_id::mul, function_id::div};
        std::vector<std::unique_ptr<ast::node>> arguments;
        arguments.push_back(lower_expression(*value.left, remaining));
        arguments.push_back(lower_expression(*value.right, remaining));
        return std::make_unique<ast::node>(
          ast::function_call{functions[value.operation], std::move(arguments), type});
      } else if constexpr (std::is_same_v<T, c_api::plan::choice>) {
        std::vector<ast::case_expr::when_then> cases;
        for (const auto& branch : value.branches)
          cases.push_back({lower_expression(*branch.condition, remaining),
                           lower_expression(*branch.value, remaining)});
        return std::make_unique<ast::node>(
          ast::case_expr{std::move(cases), lower_expression(*value.otherwise, remaining), type});
      } else if constexpr (std::is_same_v<T, c_api::plan::negation> ||
                           std::is_same_v<T, c_api::plan::is_null> ||
                           std::is_same_v<T, c_api::plan::is_not_null>) {
        constexpr auto kind = std::is_same_v<T, c_api::plan::negation> ? ast::unary_op::kind::op_not
                              : std::is_same_v<T, c_api::plan::is_null>
                                ? ast::unary_op::kind::op_is_null
                                : ast::unary_op::kind::op_is_not_null;
        return std::make_unique<ast::node>(
          ast::unary_op{kind, lower_expression(*value.input, remaining)});
      } else if constexpr (std::is_same_v<T, c_api::plan::like> ||
                           std::is_same_v<T, c_api::plan::year> ||
                           std::is_same_v<T, c_api::plan::substring>) {
        std::vector<std::unique_ptr<ast::node>> arguments;
        arguments.push_back(lower_expression(*value.input, remaining));
        if constexpr (std::is_same_v<T, c_api::plan::like>) {
          consume_nodes(remaining);
          arguments.push_back(std::make_unique<ast::node>(
            ast::constant{value.pattern, logical_type::make(type_id::VARCHAR)}));
        }
        if constexpr (std::is_same_v<T, c_api::plan::substring>) {
          consume_nodes(remaining, 2);
          arguments.push_back(std::make_unique<ast::node>(
            ast::constant{std::int64_t{value.start}, logical_type::make(type_id::BIGINT)}));
          arguments.push_back(std::make_unique<ast::node>(
            ast::constant{std::int64_t{value.length}, logical_type::make(type_id::BIGINT)}));
        }
        constexpr auto function = std::is_same_v<T, c_api::plan::like>   ? function_id::like
                                  : std::is_same_v<T, c_api::plan::year> ? function_id::year
                                                                         : function_id::substring;
        return std::make_unique<ast::node>(
          ast::function_call{function, std::move(arguments), type});
      } else {
        throw not_implemented_exception("Unsupported plan expression");
      }
    },
    expression.value);
}

}  // namespace

std::unique_ptr<ast::node> lower_prepared_expression(const sirius_expression& expression)
{
  if (expression.expanded_nodes > c_api::plan::max_expanded_nodes) {
    throw not_implemented_exception("Plan expression expands to more than {} nodes",
                                    c_api::plan::max_expanded_nodes);
  }
  std::size_t remaining = c_api::plan::max_expanded_nodes;
  return lower_expression(expression, remaining);
}

std::unique_ptr<ast::node> lower_prepared_expression(const sirius_expression& expression,
                                                     std::size_t& remaining_nodes)
{
  return lower_expression(expression, remaining_nodes);
}

}  // namespace sirius::planner
