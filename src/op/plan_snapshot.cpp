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

#include "op/plan_snapshot.hpp"

#include "op/plan_walk.hpp"
#include "op/sirius_physical_dense_count_join.hpp"
#include "op/sirius_physical_operator.hpp"
#include "op/sirius_physical_replicate.hpp"

#include <utility>

namespace sirius::op {

plan_snapshot::node::node(SiriusPhysicalOperatorType type,
                          std::string name,
                          std::size_t estimated_cardinality,
                          node_role role,
                          display_params params,
                          std::vector<node> children)
  : _type(type),
    _name(std::move(name)),
    _estimated_cardinality(estimated_cardinality),
    _role(role),
    _params(std::move(params)),
    _children(std::move(children))
{
}

plan_snapshot::plan_snapshot(node root) : _root(std::move(root)) {}

plan_snapshot plan_snapshot::capture(sirius_physical_operator const& root)
{
  plan_walk::require_plan_root(root);
  return plan_snapshot{capture_node(root)};
}

plan_snapshot::node plan_snapshot::capture_node(sirius_physical_operator const& op)
{
  auto const owned = plan_walk::owned_children(op);
  std::vector<node> children;
  children.reserve(owned.size());
  for (auto const& child : owned) {
    children.push_back(capture_node(child.get()));
  }

  auto role = [&]() -> node_role {
    if (plan_walk::is_routing_only(op)) {
      D_ASSERT(!op.has_operator_id());
      return routing_only{};
    }
    // get_operator_id() throws on an unnumbered operator.
    return executed{op.has_operator_id() ? std::optional<std::size_t>{op.get_operator_id()}
                                         : std::nullopt};
  }();
  display_params params;
  if (auto const* replicate = dynamic_cast<sirius_physical_replicate const*>(&op)) {
    auto const& limits = replicate->output_limits();
    params             = replicate_params{limits.max_rows, limits.max_bytes};
  }
  if (auto const* join = dynamic_cast<sirius_physical_dense_count_join const*>(&op)) {
    params = dense_count_join_params{join->preserved_key_idx(),
                                     join->counted_key_idx(),
                                     join->counted_value_idx(),
                                     join->max_bins_bytes()};
  }
  return node{op.type,
              op.get_name(),
              op.estimated_cardinality,
              std::move(role),
              std::move(params),
              std::move(children)};
}

}  // namespace sirius::op
