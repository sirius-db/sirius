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

// The task creator's device choice on an admitted subset, without GPUs: the manager loop picks a
// GPU for a task's input (resident_gpu_placement for GPU-resident data) and then hands the pick
// to admission_clamp::confine. The tests below make the same two calls for each task.

// test
#include <catch.hpp>

// sirius
#include <creator/admission_clamp.hpp>
#include <memory/admitted_gpu_set.hpp>
#include <memory/resident_gpu_placement.hpp>

// standard library
#include <array>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

using sirius::creator::admission_clamp;
using sirius::memory::admitted_gpu_set;
using sirius::memory::resident_gpu_placement;

namespace {

/// Four GPUs, the query admitted to the first two.
constexpr std::array<int, 2> admitted{0, 1};
constexpr std::size_t full_gpu_count = 4;

}  // namespace

TEST_CASE("an admitted set admits its members, and every GPU when it is empty",
          "[task_creator][admission]")
{
  REQUIRE(admitted_gpu_set{}.admits_all());
  REQUIRE(admitted_gpu_set{}.contains(7));

  admitted_gpu_set const set{admitted};
  REQUIRE_FALSE(set.admits_all());
  REQUIRE(set.size() == 2u);
  REQUIRE(set.contains(0));
  REQUIRE(set.contains(1));
  REQUIRE_FALSE(set.contains(2));

  std::vector<int> const from_vector{3};
  REQUIRE(admitted_gpu_set{from_vector}.contains(3));
  REQUIRE_FALSE(admitted_gpu_set{from_vector}.contains(0));
}

TEST_CASE("the clamp moves only the tasks that could leave the admitted GPUs",
          "[task_creator][admission]")
{
  admission_clamp clamp;

  // A preference for an admitted GPU is kept.
  REQUIRE(clamp.confine(1, admitted, full_gpu_count) == 1);
  // No admitted set recorded: nothing to confine to.
  REQUIRE(clamp.confine(3, {}, full_gpu_count) == 3);
  REQUIRE_FALSE(clamp.confine(std::nullopt, {}, full_gpu_count).has_value());
  // A query on every GPU keeps its unpreferred tasks unpreferred.
  std::array<int, 4> const all{0, 1, 2, 3};
  REQUIRE_FALSE(clamp.confine(std::nullopt, all, full_gpu_count).has_value());

  // None of those advanced the counter. A preference for an excluded GPU and no preference on a
  // subset both take the next admitted GPU.
  REQUIRE(clamp.confine(3, admitted, full_gpu_count) == 0);
  REQUIRE(clamp.confine(std::nullopt, admitted, full_gpu_count) == 1);
  REQUIRE(clamp.confine(2, admitted, full_gpu_count) == 0);
}

TEST_CASE("chunks on excluded GPUs stay balanced with unpreferred tasks between them",
          "[task_creator][admission][resident_gpu_placement]")
{
  // The task order that separates the placement walk from the clamp: a GPU-resident chunk on an
  // excluded GPU, then a task without a preference, repeated.
  std::vector<int> chunks;
  std::vector<int> unpreferred;

  SECTION("picked among the admitted GPUs first, as the task creator does")
  {
    resident_gpu_placement placement;
    admission_clamp clamp;
    for (int task = 0; task < 4; ++task) {
      int const owner = 2 + task % 2;
      chunks.push_back(
        clamp.confine(placement.gpu_for_home(owner, admitted), admitted, full_gpu_count).value());
      unpreferred.push_back(clamp.confine(std::nullopt, admitted, full_gpu_count).value());
    }
    // The chunks alternate on their own walk, whatever the unpreferred tasks do to the clamp.
    REQUIRE(chunks == std::vector<int>{0, 1, 0, 1});
    REQUIRE(unpreferred == std::vector<int>{0, 1, 0, 1});
  }

  SECTION("data spread over excluded GPUs takes the same walk")
  {
    resident_gpu_placement placement;
    admission_clamp clamp;
    std::vector<std::pair<int, std::size_t>> const excluded_bytes{{2, 100}, {3, 50}};
    for (int task = 0; task < 4; ++task) {
      chunks.push_back(
        clamp.confine(placement.gpu_for_bytes(excluded_bytes, admitted), admitted, full_gpu_count)
          .value());
      unpreferred.push_back(clamp.confine(std::nullopt, admitted, full_gpu_count).value());
    }
    REQUIRE(chunks == std::vector<int>{0, 1, 0, 1});
    REQUIRE(unpreferred == std::vector<int>{0, 1, 0, 1});
  }

  SECTION("left to the clamp, every chunk lands on one GPU")
  {
    // What the placement walk is for. A chunk that keeps its excluded home as its preference is
    // moved by the clamp, on the counter the unpreferred tasks advance too, so the chunks only
    // ever see its even values.
    admission_clamp clamp;
    for (int task = 0; task < 4; ++task) {
      int const owner = 2 + task % 2;
      chunks.push_back(clamp.confine(owner, admitted, full_gpu_count).value());
      unpreferred.push_back(clamp.confine(std::nullopt, admitted, full_gpu_count).value());
    }
    REQUIRE(chunks == std::vector<int>{0, 0, 0, 0});
    REQUIRE(unpreferred == std::vector<int>{1, 1, 1, 1});
  }
}
