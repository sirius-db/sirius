// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstddef>
#include <memory>

struct sirius_expression;

namespace sirius::ast {
struct node;
}

namespace sirius::planner {

/// Bind a typed and scoped public plan expression to the execution AST.
/// Throws not_implemented_exception if the expression cannot be represented by the engine.
std::unique_ptr<ast::node> lower_prepared_expression(const sirius_expression& expression);

// Consume a shared expansion budget, for a projection containing several expressions.
std::unique_ptr<ast::node> lower_prepared_expression(const sirius_expression& expression,
                                                     std::size_t& remaining_nodes);

}  // namespace sirius::planner
