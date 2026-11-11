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

#include "op/sirius_physical_operator.hpp"

#include <string>
#include <vector>

namespace duckdb {
struct DBConfig;
}  // namespace duckdb

namespace sirius::meld {

/// Adds the meld_units setting, off by default, which has the engine run place_meld_units.
void add_meld_units_option(duckdb::DBConfig& config);

/// What became of an operator of a kind Meld is to take: a filter, a projection, a join or an
/// aggregate.
struct placement {
  op::SiriusPhysicalOperatorType type;
  /// Why it stays with Sirius, or empty when a Meld unit computes it.
  std::string why;

  [[nodiscard]] bool in_meld() const noexcept { return why.empty(); }
};

/**
 * @brief Hands to Meld each aggregate, grouped or not, whose input is filters and projections over
 * a table scan, and the filters and projections over a table scan or the merge of an aggregate's
 * partials that feed a partition, a concat, a sort or the result, where Meld takes the plan.
 *
 * A Meld aggregate whose Meld unit computes the per-batch partial takes the aggregate's place, and
 * a Meld filter or projection answering the rows takes the place of the top filter or projection.
 * What the unit reads becomes its child in place of the operators the unit computes. The root
 * projection the result collector holds stays, passing on the columns of the Meld projection below
 * it. What Meld refuses stays as it was. Runs before the plan's parents are set. Answers what
 * became of every operator of a kind Meld is to take.
 */
std::vector<placement> place_meld_units(op::sirius_physical_operator& plan);

/// What the latest call of place_meld_units answered, in this process.
std::vector<placement> latest_placements();

}  // namespace sirius::meld
