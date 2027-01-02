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

#pragma once

#include "expression/ast/order_modifier.hpp"

#include <cudf/types.hpp>

#include <utility>

namespace sirius::op {

/// cuDF reverses null precedence for descending keys. Flip it here to keep SQL's
/// NULLS FIRST/LAST absolute in either direction.
inline cudf::null_order to_cudf_null_order(cudf::order order, ast::null_placement nulls)
{
  bool const before = (nulls == ast::null_placement::first) != (order == cudf::order::DESCENDING);
  return before ? cudf::null_order::BEFORE : cudf::null_order::AFTER;
}

inline std::pair<cudf::order, cudf::null_order> to_cudf_sort_order(ast::order_modifier modifier)
{
  auto const order = modifier.direction == ast::sort_direction::descending ? cudf::order::DESCENDING
                                                                           : cudf::order::ASCENDING;
  return {order, to_cudf_null_order(order, modifier.nulls)};
}

}  // namespace sirius::op
