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

#include "catch.hpp"
#include "planner/gpu_placement_policy.hpp"
#include "planner/gpu_selection.hpp"

#include <cstddef>
#include <vector>

using sirius::planner::gpu_candidate;
using sirius::planner::gpu_placement_policy;
using sirius::planner::placement_reads_load;
using sirius::planner::queries_holding;
using sirius::planner::select_gpus;

namespace {

using ids = std::vector<int>;

constexpr auto prefix       = gpu_placement_policy::prefix;
constexpr auto least_loaded = gpu_placement_policy::least_loaded;

/// GPUs 0..loads.size()-1 with the given loads, `per_node` GPUs to a NUMA node (0 = unknown).
std::vector<gpu_candidate> fleet_of(std::vector<std::size_t> const& loads, int per_node = 0)
{
  std::vector<gpu_candidate> fleet;
  for (int id = 0; id < static_cast<int>(loads.size()); ++id) {
    fleet.push_back({id, loads[static_cast<std::size_t>(id)], per_node > 0 ? id / per_node : -1});
  }
  return fleet;
}

}  // namespace

TEST_CASE("gpu_placement_policy has a name for every value", "[gpu_selection]")
{
  CHECK(to_string(prefix) == "prefix");
  CHECK(to_string(least_loaded) == "least_loaded");
}

TEST_CASE("select_gpus takes every GPU when the count covers the fleet", "[gpu_selection]")
{
  for (auto const policy : {prefix, least_loaded}) {
    CHECK(select_gpus(policy, fleet_of({3, 0, 0, 0}), 4) == ids{0, 1, 2, 3});
    CHECK(select_gpus(policy, fleet_of({3, 0, 0, 0}), 9) == ids{0, 1, 2, 3});
    CHECK(select_gpus(policy, fleet_of({3, 0, 0, 0}), 0).empty());
    CHECK(select_gpus(policy, {}, 2).empty());
  }
}

TEST_CASE("placement reads the load only when least_loaded has GPUs to choose between",
          "[gpu_selection]")
{
  CHECK(placement_reads_load(least_loaded, 1, 4));
  CHECK(placement_reads_load(least_loaded, 3, 4));
  // Nothing to choose: no GPU, every GPU, or more than there are.
  CHECK_FALSE(placement_reads_load(least_loaded, 0, 4));
  CHECK_FALSE(placement_reads_load(least_loaded, 4, 4));
  CHECK_FALSE(placement_reads_load(least_loaded, 9, 4));
  CHECK_FALSE(placement_reads_load(least_loaded, 1, 0));
  for (std::size_t count = 0; count <= 5; ++count) {
    CHECK_FALSE(placement_reads_load(prefix, count, 4));
  }
}

TEST_CASE("prefix placement ignores load and NUMA nodes", "[gpu_selection]")
{
  CHECK(select_gpus(prefix, fleet_of({5, 5, 0, 0}), 2) == ids{0, 1});
  CHECK(select_gpus(prefix, fleet_of({1, 0, 0, 0}, 2), 1) == ids{0});
  // Device ids need not be contiguous.
  CHECK(select_gpus(prefix, {{2, 4, -1}, {5, 0, -1}, {7, 0, -1}}, 2) == ids{2, 5});
}

TEST_CASE("least_loaded placement on an idle fleet starts from the lowest id", "[gpu_selection]")
{
  CHECK(select_gpus(least_loaded, fleet_of({0, 0, 0, 0}), 2) == ids{0, 1});
  // One node: the prefix.
  CHECK(select_gpus(least_loaded, fleet_of({0, 0, 0, 0}, 4), 2) == ids{0, 1});
  // Two nodes of two.
  CHECK(select_gpus(least_loaded, fleet_of({0, 0, 0, 0}, 2), 1) == ids{0});
  CHECK(select_gpus(least_loaded, fleet_of({0, 0, 0, 0}, 2), 2) == ids{0, 2});
  CHECK(select_gpus(least_loaded, fleet_of({0, 0, 0, 0}, 2), 3) == ids{0, 1, 2});
}

TEST_CASE("least_loaded placement takes idle GPUs before busy ones", "[gpu_selection]")
{
  // One query on 0 and 1: the next pair is disjoint from it.
  CHECK(select_gpus(least_loaded, fleet_of({1, 1, 0, 0}), 2) == ids{2, 3});
  // Every GPU held once: ties go to the lowest ids.
  CHECK(select_gpus(least_loaded, fleet_of({1, 1, 1, 1}), 2) == ids{0, 1});
  // Load first, id second; the result is in id order.
  CHECK(select_gpus(least_loaded, fleet_of({2, 0, 1, 0}), 2) == ids{1, 3});
  CHECK(select_gpus(least_loaded, fleet_of({2, 0, 1, 0}), 3) == ids{1, 2, 3});
  CHECK(select_gpus(least_loaded, fleet_of({0, 1, 2, 3}), 1) == ids{0});
  CHECK(select_gpus(least_loaded, {{2, 4, -1}, {5, 0, -1}, {7, 1, -1}}, 2) == ids{5, 7});
}

TEST_CASE("least_loaded placement spreads a set over the NUMA nodes when that costs no load",
          "[gpu_selection]")
{
  // Two nodes of four. Node 0 has one idle GPU and node 1 two: {0, 4} and {4, 5} carry the same
  // load, and {0, 4} has a GPU on each node.
  CHECK(select_gpus(least_loaded, fleet_of({0, 1, 1, 1, 0, 0, 1, 1}, 4), 2) == ids{0, 4});
  // Both nodes have an idle pair: the lowest idle GPU of each.
  CHECK(select_gpus(least_loaded, fleet_of({1, 0, 0, 1, 0, 0, 1, 1}, 4), 2) == ids{1, 4});
  // Node numbers do not matter, only which GPUs share one.
  CHECK(select_gpus(least_loaded, {{0, 0, 1}, {1, 0, 1}, {2, 0, 0}, {3, 0, 0}}, 2) == ids{0, 2});
  CHECK(select_gpus(least_loaded, {{0, 0, 1}, {1, 0, 1}, {2, 0, 0}, {3, 0, 0}}, 1) == ids{0});
  // Nodes whose GPU ids interleave: the first two ids are on different nodes already.
  CHECK(select_gpus(least_loaded, {{0, 0, 0}, {1, 0, 1}, {2, 0, 0}, {3, 0, 1}}, 2) == ids{0, 1});
  // Two nodes of two, one GPU of node 0 busy: {1, 2}, not node 1's pair.
  CHECK(select_gpus(least_loaded, fleet_of({1, 0, 0, 0}, 2), 2) == ids{1, 2});
  // A GPU that is in the set for its load counts for its node: the second comes from node 1.
  CHECK(select_gpus(least_loaded, fleet_of({0, 1, 1, 1}, 2), 2) == ids{0, 2});
  // Three GPUs of two nodes of three: two from the node of the lowest id.
  CHECK(select_gpus(least_loaded, fleet_of({0, 0, 0, 0, 0, 0}, 3), 3) == ids{0, 1, 3});
}

TEST_CASE("least_loaded placement does not trade load for NUMA nodes", "[gpu_selection]")
{
  // One node idle and the other busy: both GPUs come from the idle node.
  CHECK(select_gpus(least_loaded, fleet_of({0, 0, 1, 1}, 2), 2) == ids{0, 1});
  CHECK(select_gpus(least_loaded, fleet_of({1, 1, 0, 0}, 2), 2) == ids{2, 3});
  // One idle GPU on each node.
  CHECK(select_gpus(least_loaded, fleet_of({0, 1, 1, 1, 0, 1, 1, 1}, 4), 2) == ids{0, 4});
  // More GPUs than a node has.
  CHECK(select_gpus(least_loaded, fleet_of({1, 0, 0, 0, 0, 0, 0, 0}, 4), 5) == ids{1, 2, 3, 4, 5});
}

TEST_CASE("least_loaded placement counts GPUs whose NUMA node is unknown as one node",
          "[gpu_selection]")
{
  CHECK(select_gpus(least_loaded, fleet_of({1, 0, 0, 0}), 2) == ids{1, 2});
  // GPUs 0 and 1 are on node 0; the node of 2 and 3 is unknown.
  CHECK(select_gpus(least_loaded, {{0, 1, 0}, {1, 1, 0}, {2, 0, -1}, {3, 0, -1}}, 2) == ids{2, 3});
  CHECK(select_gpus(least_loaded, {{0, 0, 0}, {1, 0, 0}, {2, 0, -1}, {3, 0, -1}}, 2) == ids{0, 2});
}

TEST_CASE("queries_holding counts the running queries admitted to a GPU", "[gpu_selection]")
{
  std::vector<ids> const held{{0, 1}, {1, 2}, {}, {1}};
  CHECK(queries_holding(0, held) == 1);
  CHECK(queries_holding(1, held) == 3);
  CHECK(queries_holding(2, held) == 1);
  CHECK(queries_holding(3, held) == 0);
  CHECK(queries_holding(0, {}) == 0);
}

TEST_CASE("least_loaded placement spreads queries admitted one after another", "[gpu_selection]")
{
  // Two nodes of two.
  std::vector<ids> held;
  auto const admit = [&](std::size_t count) {
    std::vector<gpu_candidate> fleet;
    for (int id = 0; id < 4; ++id) {
      fleet.push_back({id, queries_holding(id, held), id / 2});
    }
    held.push_back(select_gpus(least_loaded, std::move(fleet), count));
    return held.back();
  };

  SECTION("one GPU each: every GPU is used once before any twice")
  {
    CHECK(admit(1) == ids{0});
    CHECK(admit(1) == ids{1});
    CHECK(admit(1) == ids{2});
    CHECK(admit(1) == ids{3});
    CHECK(admit(1) == ids{0});
    // A pair now takes the lightest GPU of each node.
    CHECK(admit(2) == ids{1, 2});
  }

  SECTION("two GPUs each: disjoint pairs, each with a GPU on both nodes")
  {
    CHECK(admit(2) == ids{0, 2});
    CHECK(admit(2) == ids{1, 3});
    CHECK(admit(2) == ids{0, 2});
  }
}
