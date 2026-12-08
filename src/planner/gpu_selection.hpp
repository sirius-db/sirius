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

#include "planner/gpu_placement_policy.hpp"

#include <algorithm>
#include <cstddef>
#include <map>
#include <span>
#include <vector>

namespace sirius::planner {

/// A GPU a query can be admitted to.
struct gpu_candidate {
  int id{0};
  /// Running queries admitted to this GPU.
  std::size_t load{0};
  /// The GPU's NUMA node, negative when unknown.
  int numa_node{-1};
};

/// How many of @p held, the GPU sets of the running queries, contain @p gpu.
[[nodiscard]] inline std::size_t queries_holding(int gpu,
                                                 std::span<std::vector<int> const> held) noexcept
{
  return static_cast<std::size_t>(std::ranges::count_if(
    held, [gpu](auto const& set) { return std::ranges::find(set, gpu) != set.end(); }));
}

/// Whether taking @p count of @p fleet_size GPUs under @p policy depends on their load and NUMA
/// nodes. It does not under `prefix`, nor when the set is empty or the whole fleet: select_gpus
/// then returns the first @p count ids whatever the candidates carry.
[[nodiscard]] constexpr bool placement_reads_load(gpu_placement_policy policy,
                                                  std::size_t count,
                                                  std::size_t fleet_size) noexcept
{
  return policy == gpu_placement_policy::least_loaded && count != 0 && count < fleet_size;
}

/**
 * @brief The GPUs a query is admitted to: @p count of @p fleet, or all of them when @p count is
 * the fleet size or more. Ascending ids.
 *
 * @p fleet is in ascending id order without duplicates. `prefix` takes its first @p count.
 * `least_loaded` takes a set with the smallest total load. Among the GPUs that tie for its last
 * places it takes the one whose NUMA node has the fewest GPUs of the set so far, and then the
 * lower id, so the set covers as many nodes as it can: data pinned in host memory is spread over
 * the nodes of every GPU, and a chunk on a node without a GPU of the set has no local GPU to go
 * to. GPUs whose node is unknown count as one node.
 */
[[nodiscard]] inline std::vector<int> select_gpus(gpu_placement_policy policy,
                                                  std::vector<gpu_candidate> fleet,
                                                  std::size_t count)
{
  count = std::min(count, fleet.size());
  if (placement_reads_load(policy, count, fleet.size())) {
    std::ranges::sort(fleet, [](gpu_candidate const& a, gpu_candidate const& b) {
      return a.load != b.load ? a.load < b.load : a.id < b.id;
    });
    // Every GPU lighter than the last one that fits is in the set; the rest tie.
    auto const boundary = fleet[count - 1].load;
    std::vector<gpu_candidate> chosen;
    std::vector<gpu_candidate> tied;
    std::map<int, std::size_t> on_node;
    for (auto const& gpu : fleet) {
      if (gpu.load < boundary) {
        chosen.push_back(gpu);
        ++on_node[gpu.numa_node];
      } else if (gpu.load == boundary) {
        tied.push_back(gpu);
      }
    }
    while (chosen.size() < count) {
      auto const next = std::ranges::min_element(
        tied, {}, [&on_node](gpu_candidate const& gpu) { return on_node[gpu.numa_node]; });
      ++on_node[next->numa_node];
      chosen.push_back(*next);
      tied.erase(next);
    }
    fleet = std::move(chosen);
    std::ranges::sort(fleet, {}, &gpu_candidate::id);
  }
  std::vector<int> ids;
  ids.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    ids.push_back(fleet[i].id);
  }
  return ids;
}

}  // namespace sirius::planner
