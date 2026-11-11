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

#include "expression/ast/node.hpp"
#include "helper/logical_type.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace sirius::meld {

/**
 * @brief A run of Sirius operators to hand to Meld: filters and projections over a batch, bottom
 * up, and the aggregate they feed, grouped or not, if they feed one.
 */
struct meld_chain {
  /// Keeps its input's columns, of the rows @p condition holds for.
  struct filter {
    sirius::ast::node const* condition;
  };
  /// Replaces its input's columns with @p expressions.
  struct projection {
    std::vector<sirius::ast::node const*> expressions;
  };
  using step = std::variant<filter, projection>;

  /// One column of the aggregate's partial, over a column of what the last step yields.
  struct partial {
    enum class kind { count_star, count, sum, min, max };
    kind what;
    std::uint32_t column = 0;
  };

  struct aggregation {
    /// The columns the aggregate groups by, as positions in what the last step yields. None for
    /// an ungrouped aggregate.
    std::vector<std::uint32_t> keys;
    std::vector<partial> partials;
  };

  std::vector<sirius::logical_type> input_types;
  std::vector<step> steps;
  /// None for a chain that answers the rows its last step yields.
  std::optional<aggregation> aggregate;
};

/**
 * @brief The partials Sirius's ungrouped aggregate computes for @p aggregates: AVG as its SUM and
 * its COUNT, every other aggregate as itself.
 *
 * Returns std::nullopt and says why in @p why for a DISTINCT or ordered aggregate, an aggregate
 * over an expression, and the aggregates Meld does not support.
 */
std::optional<std::vector<meld_chain::partial>> partials_of(
  std::vector<sirius::ast::aggregate const*> const& aggregates, std::string& why);

struct meld_plan {
  /// The plan as Meld's assembly, as its printer writes it.
  std::string text;
  /// The names the plan reads the batch's columns by, in the batch's order.
  std::vector<std::string> column_names;
};

/**
 * @brief The Meld plan computing @p chain's per-batch partial: the keys, then a column per partial,
 * one row per group, or one row in all when there are no keys. A chain without an aggregate
 * answers the rows its last step keeps.
 *
 * Returns std::nullopt and says why in @p why for what Meld does not support in this version:
 * decimals, integer sums, floating point keys, physical carriers, and the expressions it has no
 * counterpart for.
 */
std::optional<meld_plan> write_meld_plan(meld_chain const& chain, std::string& why);

}  // namespace sirius::meld
