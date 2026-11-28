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

#include <expression/ast/node.hpp>
#include <expression_evaluator/nvrtc/poison_mask.hpp>

#include <cstdint>
#include <unordered_map>

namespace sirius::nvrtc {

/** @brief An evaluated Materialization Boundary, as the kernel that reads its column takes it. */
struct boundary_column {
  std::uint32_t column_index{0};  ///< Its evaluated column in the kernel input.
  poison_mask poison;  ///< The rows whose evaluation raised Overflow Poison; empty when none did.
};

/**
 * @brief A map of pre-materialized subexpression nodes to their table column indices.
 *
 * The result of a materialized subexpression that was computed outside the compiling evaluator is
 * stored in input table columns appended to the end of the sequence of original input columns. The
 * map owns the Poison Mask of each column, so it must outlive the launch of the kernel that reads
 * them.
 */
using boundary_column_map = std::unordered_map<sirius::ast::node const*, boundary_column>;

}  // namespace sirius::nvrtc
