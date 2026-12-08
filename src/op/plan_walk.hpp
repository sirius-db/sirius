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

#include <cstddef>
#include <functional>
#include <ranges>
#include <utility>
#include <vector>

namespace sirius::op {

class sirius_physical_operator;

//! The canonical walk over a Sirius physical plan from a plan root: `create_plan` output, or
//! the same tree after engine initialization (which may rewrite it).
//!
//! It follows only owning edges (`children[]`, in index order), so each operator instance is
//! visited exactly once and the walk stays valid on any well-formed plan. It never follows
//! back-pointers such as `_parent_op`, a merge's `child_op` or a CTE's `cte_scans`.
//! `get_children()` is not reused because it follows RESULT_COLLECTOR's non-owning `plan`
//! reference; a RESULT_COLLECTOR root is rejected, resolve it with `plan_root` first.
class plan_walk {
 public:
  using operator_ref = std::reference_wrapper<sirius_physical_operator const>;

  //! The plan root under the engine root @p engine_root: a RESULT_COLLECTOR's `plan`; any other
  //! root (e.g. COPY_TO_FILE) as is.
  [[nodiscard]] static sirius_physical_operator const& plan_root(
    sirius_physical_operator const& engine_root);
  static sirius_physical_operator const& plan_root(sirius_physical_operator const&&) = delete;

  //! Throws `sirius::internal_exception` if @p root is a RESULT_COLLECTOR, whose tree hangs off its
  //! non-owning `plan` reference and would walk as a single node.
  static void require_plan_root(sirius_physical_operator const& root);

  //! The operators @p op owns, in execution-independent order: non-null `children[]` by index.
  [[nodiscard]] static std::vector<operator_ref> owned_children(sirius_physical_operator const& op);
  static std::vector<operator_ref> owned_children(sirius_physical_operator const&&) = delete;

  //! Whether @p op only routes data between pipelines and is never scheduled or numbered by
  //! pipeline conversion (CTE_SCAN).
  [[nodiscard]] static bool is_routing_only(sirius_physical_operator const& op) noexcept;

  //! Visit every operator owned by @p root, @p root included, parent before children.
  //! @p visit is called as `visit(sirius_physical_operator const&, std::size_t depth)`, with the
  //! root at depth 0.
  //! Throws as `require_plan_root` does.
  template <class F>
  static void pre_order(sirius_physical_operator const& root, F&& visit)
  {
    require_plan_root(root);
    std::vector<std::pair<operator_ref, std::size_t>> pending;
    pending.emplace_back(root, 0);
    while (!pending.empty()) {
      auto const [op, depth] = pending.back();
      pending.pop_back();
      visit(op.get(), depth);
      auto const children = owned_children(op.get());
      for (auto const& child : std::views::reverse(children)) {
        pending.emplace_back(child, depth + 1);
      }
    }
  }
};

}  // namespace sirius::op
