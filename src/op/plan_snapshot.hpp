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

#include "op/sirius_physical_operator_type.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace sirius::op {

class sirius_physical_operator;

//! An immutable value copy of a Sirius physical plan's operator tree.
//!
//! It holds no pointer into the plan, so it stays valid after the plan is destroyed. It mirrors
//! `plan_walk`: one node per owned operator, children in `owned_children` order.
//!
//! Sirius declines LOGICAL_SECURE_VIEW, so no node stands for a secure view. If that is ever
//! supported, capture must collapse at that boundary as DuckDB's profiler does.
class plan_snapshot {
 public:
  //! A node that is not routing-only (structurally: every non-CTE_SCAN operator).
  struct executed {
    //! The id `pipeline::assign_operator_ids` assigned. Guaranteed only after engine
    //! initialization; a bare converter skips the root meta pipeline. Unique within a query only
    //! if the plan was converted once, as numbering restarts at 0 per conversion.
    std::optional<std::size_t> operator_id;
  };
  //! A node pipeline conversion never schedules or numbers (see `plan_walk::is_routing_only`).
  struct routing_only {};
  using node_role = std::variant<executed, routing_only>;

  //! Positive limits per REPLICATE output batch. SIZE_MAX for max_bytes disables byte accounting.
  struct replicate_params {
    std::int32_t max_rows;
    std::size_t max_bytes;
  };
  struct dense_count_join_params {
    std::size_t preserved_key_idx;
    std::size_t counted_key_idx;
    //! COUNT(col) input column; nullopt means COUNT(*).
    std::optional<std::size_t> counted_value_idx;
    std::uint64_t max_bins_bytes;
  };
  using display_params = std::variant<std::monostate, replicate_params, dense_count_join_params>;

  class node {
   public:
    [[nodiscard]] SiriusPhysicalOperatorType type() const noexcept { return _type; }
    //! The operator's `get_name()`, without any display prefix.
    [[nodiscard]] std::string const& name() const& noexcept { return _name; }
    std::string const& name() const&& = delete;
    [[nodiscard]] std::size_t estimated_cardinality() const noexcept
    {
      return _estimated_cardinality;
    }
    [[nodiscard]] node_role const& role() const& noexcept { return _role; }
    node_role const& role() const&& = delete;
    [[nodiscard]] display_params const& params() const& noexcept { return _params; }
    display_params const& params() const&& = delete;
    [[nodiscard]] bool is_routing_only() const noexcept
    {
      return std::holds_alternative<routing_only>(_role);
    }
    //! See `executed::operator_id`; always absent on routing-only nodes.
    [[nodiscard]] std::optional<std::size_t> operator_id() const noexcept
    {
      auto const* e = std::get_if<executed>(&_role);
      return e != nullptr ? e->operator_id : std::nullopt;
    }
    [[nodiscard]] std::vector<node> const& children() const& noexcept { return _children; }
    std::vector<node> const& children() const&& = delete;

   private:
    friend class plan_snapshot;

    node(SiriusPhysicalOperatorType type,
         std::string name,
         std::size_t estimated_cardinality,
         node_role role,
         display_params params,
         std::vector<node> children);

    SiriusPhysicalOperatorType _type;
    std::string _name;
    std::size_t _estimated_cardinality;
    node_role _role;
    display_params _params;
    std::vector<node> _children;
  };

  //! Copy the tree owned by @p root, a plan root (`create_plan` output, or after engine
  //! initialization). Throws as `plan_walk::require_plan_root` does.
  [[nodiscard]] static plan_snapshot capture(sirius_physical_operator const& root);

  [[nodiscard]] node const& root() const& noexcept { return _root; }
  node const& root() const&& = delete;

 private:
  explicit plan_snapshot(node root);

  [[nodiscard]] static node capture_node(sirius_physical_operator const& op);

  node _root;
};

}  // namespace sirius::op
