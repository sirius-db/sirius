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

#include "op/dynamic_filter/detail/union_plan.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>

namespace sirius::op::detail {

std::vector<std::uint8_t> union_plan::island::sources_for(std::uint8_t member) const
{
  std::vector<std::uint8_t> sources;
  sources.reserve(contributors.size());
  for (auto const contributor : contributors) {
    if (contributor != member) { sources.push_back(contributor); }
  }
  return sources;
}

union_plan union_plan::make(std::span<std::uint8_t const> island_ids,
                            std::span<bool const> contributed,
                            std::size_t root)
{
  auto const members = island_ids.size();
  if (members == 0 || members != contributed.size() || root >= members ||
      members > std::numeric_limits<std::uint8_t>::max()) {
    throw std::invalid_argument{"[union_plan::make] inconsistent members"};
  }
  union_plan plan;
  auto const add_island = [&](std::uint8_t id, std::size_t first_owner) {
    island entry{{static_cast<std::uint8_t>(first_owner)}, {}};
    for (std::size_t member = 0; member < members; ++member) {
      if (island_ids[member] != id) { continue; }
      if (member != first_owner) { entry.members.push_back(static_cast<std::uint8_t>(member)); }
      if (contributed[member]) { entry.contributors.push_back(static_cast<std::uint8_t>(member)); }
    }
    plan.islands.push_back(std::move(entry));
  };
  add_island(island_ids[root], root);
  for (std::size_t first = 0; first < members; ++first) {
    auto const id = island_ids[first];
    // An island is added at its first member.
    if (id == island_ids[root] || std::ranges::find(island_ids.first(first), id) !=
                                    island_ids.begin() + static_cast<std::ptrdiff_t>(first)) {
      continue;
    }
    auto first_owner = first;
    for (auto member = first; member < members; ++member) {
      if (island_ids[member] == id && contributed[member]) {
        first_owner = member;
        break;
      }
    }
    add_island(id, first_owner);
  }
  return plan;
}

union_plan union_plan::split(std::size_t index) const
{
  union_plan plan;
  plan.islands.reserve(islands.size() + islands[index].members.size() - 1);
  for (std::size_t position = 0; position < islands.size(); ++position) {
    auto const& entry = islands[position];
    if (position != index) {
      plan.islands.push_back(entry);
      continue;
    }
    for (auto const member : entry.members) {
      bool const is_contributor =
        std::ranges::find(entry.contributors, member) != entry.contributors.end();
      plan.islands.push_back(
        {{member},
         is_contributor ? std::vector<std::uint8_t>{member} : std::vector<std::uint8_t>{}});
    }
  }
  return plan;
}

std::size_t union_plan::inputs() const noexcept
{
  return static_cast<std::size_t>(
    std::ranges::count_if(islands, [](island const& entry) { return entry.contributes(); }));
}

bool union_plan::crosses_host() const noexcept { return islands.size() >= 2 && inputs() >= 1; }

bool union_plan::moves_nothing() const noexcept
{
  return inputs() == 0 || (islands.size() == 1 && islands.front().members.size() == 1);
}

}  // namespace sirius::op::detail
