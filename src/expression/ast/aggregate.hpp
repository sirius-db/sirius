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

#pragma once

// sirius
#include "expression/aggregate_id.hpp"        // sirius::aggregate_id
#include "expression/ast/order_modifier.hpp"  // sirius::ast::order_modifier
#include "helper/logical_type.hpp"            // sirius::logical_type
#include "sirius/exception.hpp"               // sirius::internal_exception

// standard library
#include <memory>
#include <string>
#include <vector>

namespace sirius::ast {

struct node;

/**
 * @brief Sirius-native mirror of duckdb::BoundAggregateExpression.
 *
 * Mirrors function_call (variadic arguments + return_type) and adds a
 * `distinct` flag capturing duckdb::BoundAggregateExpression::IsDistinct().
 * The planner consumes supported FILTER clauses into nullable CASE projections, sharing identical
 * safe masked inputs, and rebinds filtered COUNT(*) to COUNT(mask). A FIRST's FILTER instead
 * survives as a reference to a projected BOOLEAN mask, which translation keeps as `filtered()`;
 * generic translation rejects every other surviving FILTER. An ORDER BY is represented as trailing
 * key arguments and their modifiers: `arguments()` is the aggregate's own arguments, then one key
 * per entry of `order()`, then the FILTER mask when `filtered()`.
 *
 * No default state: the only way to construct an `aggregate` is via the
 * six-argument constructor, which throws sirius::internal_exception unless the ORDER BY keys and
 * the FILTER mask leave at least one own argument. Move-only (the arguments vector holds
 * `unique_ptr<node>`); private fields with const accessors prevent
 * post-construction mutation. Moved-from instances are left in the standard
 * valid-but-unspecified state and must not be read.
 *
 * See https://github.com/sirius-db/sirius/issues/863.
 */
class aggregate {
 public:
  aggregate(sirius::aggregate_id id,
            std::vector<std::unique_ptr<node>> arguments,
            sirius::logical_type return_type,
            bool distinct,
            std::vector<order_modifier> order,
            bool filtered)
    : function_(id),
      arguments_(std::move(arguments)),
      return_type_(std::move(return_type)),
      distinct_(distinct),
      order_(std::move(order)),
      filtered_(filtered)
  {
    auto const trailing = order_.size() + (filtered_ ? 1 : 0);
    if (trailing > 0 && trailing >= arguments_.size()) {
      throw internal_exception(
        "[ast::aggregate] {} ORDER BY key(s) and {} FILTER mask leave no argument among {}",
        order_.size(),
        filtered_ ? 1 : 0,
        arguments_.size());
    }
  }

  aggregate()                                = delete;
  aggregate(aggregate const&)                = delete;
  aggregate& operator=(aggregate const&)     = delete;
  aggregate(aggregate&&) noexcept            = default;
  aggregate& operator=(aggregate&&) noexcept = default;
  ~aggregate()                               = default;

  [[nodiscard]] sirius::aggregate_id function() const noexcept { return function_; }
  [[nodiscard]] std::vector<std::unique_ptr<node>> const& arguments() const noexcept
  {
    return arguments_;
  }
  [[nodiscard]] sirius::logical_type const& return_type() const noexcept { return return_type_; }
  [[nodiscard]] bool distinct() const noexcept { return distinct_; }
  [[nodiscard]] std::vector<order_modifier> const& order() const noexcept { return order_; }
  [[nodiscard]] bool filtered() const noexcept { return filtered_; }

  [[nodiscard]] std::size_t cudf_ast_op_count() const;
  /// Display text shaped like DuckDB's Expression::ToString.
  [[nodiscard]] std::string to_string() const;

 private:
  sirius::aggregate_id function_;
  std::vector<std::unique_ptr<node>> arguments_;
  sirius::logical_type return_type_;
  bool distinct_;
  std::vector<order_modifier> order_;
  bool filtered_;
};

}  // namespace sirius::ast
