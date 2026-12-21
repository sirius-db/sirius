// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "planner/prepared_expression_lowering.hpp"

#include "c_api/engine_type.hpp"
#include "c_api/plan_internal.hpp"
#include "expression/ast/node.hpp"
#include "sirius/exception.hpp"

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

std::unique_ptr<ast::node> lower_expression(const sirius_expression& expression)
{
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
        return std::make_unique<ast::node>(ast::comparison{lower_comparison(value.operation),
                                                           lower_expression(*value.left),
                                                           lower_expression(*value.right)});
      } else if constexpr (std::is_same_v<T, c_api::plan::cast>) {
        return std::make_unique<ast::node>(ast::cast{lower_expression(*value.input), type});
      } else if constexpr (std::is_same_v<T, c_api::plan::null_literal>) {
        return std::make_unique<ast::node>(ast::constant{null_value{}, type});
      } else if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, int32_t> ||
                           std::is_same_v<T, float> || std::is_same_v<T, double> ||
                           std::is_same_v<T, bool>) {
        return std::make_unique<ast::node>(ast::constant{value, type});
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
    throw not_implemented_exception("Filter expression expands to more than {} nodes",
                                    c_api::plan::max_expanded_nodes);
  }
  return lower_expression(expression);
}

}  // namespace sirius::planner
