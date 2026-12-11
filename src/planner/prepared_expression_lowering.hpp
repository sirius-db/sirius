// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory>

struct sirius_expression;

namespace sirius::ast {
struct node;
}

namespace sirius::planner {

/// Translate an already typed and scoped public plan expression to the execution AST.
std::unique_ptr<ast::node> lower_prepared_expression(const sirius_expression& expression);

}  // namespace sirius::planner
