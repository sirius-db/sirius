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

/**
 * @file test_early_probe_activation.cpp
 * @brief Early Probe Activation: the pure decisions.
 */

#include "op/early_probe_activation.hpp"

#include <catch.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>

namespace {

namespace op = sirius::op;
using op::activation_verdict;
using op::early_probe_mode;
using op::gpu_headroom;

}  // namespace

//===----------------------------------------------------------------------===//
// Pure decisions
//===----------------------------------------------------------------------===//

TEST_CASE("decide_activation opens only when every condition holds", "[early_probe][unit]")
{
  // Every combination of the five facts; the verdict is the first failing one in a fixed order.
  for (unsigned bits = 0; bits < 32; ++bits) {
    op::activation_inputs const inputs{.eligible              = (bits & 1U) != 0,
                                       .build_layout_complete = (bits & 2U) != 0,
                                       .session_terminal      = (bits & 4U) != 0,
                                       .pending_channels      = (bits & 8U) != 0 ? 0U : 3U,
                                       .memory_admitted       = (bits & 16U) != 0};
    auto const expected = !inputs.eligible                ? activation_verdict::ineligible
                          : !inputs.build_layout_complete ? activation_verdict::build_layout_pending
                          : !inputs.session_terminal      ? activation_verdict::session_pending
                          : inputs.pending_channels != 0  ? activation_verdict::channels_pending
                          : !inputs.memory_admitted       ? activation_verdict::memory_refused
                                                          : activation_verdict::open;
    CAPTURE(bits);
    CHECK(op::decide_activation(inputs) == expected);
    CHECK((op::decide_activation(inputs) == activation_verdict::open) == (bits == 31));
  }
  STATIC_REQUIRE(op::decide_activation({}) == activation_verdict::ineligible);
}

TEST_CASE("admits_build_progress keeps every GPU at or below its spill-stop threshold",
          "[early_probe][unit]")
{
  std::array const two_gpus{gpu_headroom{.used_bytes = 10, .stop_threshold_bytes = 60},
                            gpu_headroom{.used_bytes = 40, .stop_threshold_bytes = 60}};

  SECTION("usage plus demand equal to the threshold is admitted")
  {
    CHECK(op::admits_build_progress(two_gpus, std::array<std::size_t, 2>{50, 20}));
  }
  SECTION("one GPU over its threshold refuses the join")
  {
    CHECK_FALSE(op::admits_build_progress(two_gpus, std::array<std::size_t, 2>{50, 21}));
    CHECK_FALSE(op::admits_build_progress(two_gpus, std::array<std::size_t, 2>{51, 0}));
  }
  SECTION("no demand is admitted while usage is at or below the threshold")
  {
    CHECK(op::admits_build_progress(two_gpus, std::array<std::size_t, 2>{0, 0}));
    CHECK(op::admits_build_progress(two_gpus, std::span<std::size_t const>{}));
    std::array const at_threshold{gpu_headroom{.used_bytes = 60, .stop_threshold_bytes = 60}};
    CHECK(op::admits_build_progress(at_threshold, std::array<std::size_t, 1>{0}));
  }
  SECTION("a GPU already above its threshold refuses even without demand")
  {
    std::array const above{gpu_headroom{.used_bytes = 61, .stop_threshold_bytes = 60}};
    CHECK_FALSE(op::admits_build_progress(above, std::array<std::size_t, 1>{0}));
  }
  SECTION("a demand close to the largest size does not wrap around")
  {
    auto const huge = std::numeric_limits<std::size_t>::max();
    CHECK_FALSE(op::admits_build_progress(two_gpus, std::array<std::size_t, 2>{huge, huge}));
    std::array const unbounded{gpu_headroom{.used_bytes = 1, .stop_threshold_bytes = huge}};
    CHECK(op::admits_build_progress(unbounded, std::array<std::size_t, 1>{huge - 1}));
    CHECK_FALSE(op::admits_build_progress(unbounded, std::array<std::size_t, 1>{huge}));
  }
  SECTION("a demand without a GPU to hold it is refused")
  {
    CHECK_FALSE(op::admits_build_progress(two_gpus, std::array<std::size_t, 3>{0, 0, 0}));
    CHECK_FALSE(
      op::admits_build_progress(std::span<gpu_headroom const>{}, std::array<std::size_t, 1>{0}));
  }
  STATIC_REQUIRE(
    op::admits_build_progress(std::array{gpu_headroom{.used_bytes = 1, .stop_threshold_bytes = 4}},
                              std::array<std::size_t, 1>{3}));
}

TEST_CASE("build_partition_demand is the larger of two copies and one copy with its hash table",
          "[early_probe][unit]")
{
  auto const per_row = sirius::config::BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW;

  SECTION("a build narrower than its hash table needs its bytes and the hash table")
  {
    // One 4-byte key per row: five times its bytes.
    CHECK(op::build_partition_demand(400, 100) == 400 + 100 * per_row);
    CHECK(op::build_partition_demand(400, 100) == 2000);
  }
  SECTION("a build as wide as its hash table needs twice its bytes either way")
  {
    CHECK(op::build_partition_demand(100 * per_row, 100) == 200 * per_row);
  }
  SECTION("a build wider than its hash table needs twice its bytes")
  {
    CHECK(op::build_partition_demand(6400, 100) == 12800);
    CHECK(op::build_partition_demand(6400, 0) == 12800);
  }
  SECTION("an empty partition needs nothing") { CHECK(op::build_partition_demand(0, 0) == 0); }
  SECTION("products and sums saturate")
  {
    auto const huge = std::numeric_limits<std::size_t>::max();
    CHECK(op::build_partition_demand(huge, 1) == huge);
    CHECK(op::build_partition_demand(1, huge) == huge);
    CHECK(op::build_partition_demand(huge / 2 + 1, 0) == huge);
  }
}

TEST_CASE("charge_build_partition charges a partition to the GPU that will build it",
          "[early_probe][unit]")
{
  std::array const gpus{0, 1, 2};
  std::array<std::size_t, 3> demand{};

  SECTION("a pinned partition is charged to its GPU alone")
  {
    op::charge_build_partition(demand, gpus, 1, 300);
    CHECK(demand == std::array<std::size_t, 3>{0, 300, 0});
  }
  SECTION("the charges of several partitions add up per GPU")
  {
    op::charge_build_partition(demand, gpus, 1, 300);
    op::charge_build_partition(demand, gpus, 0, 30);
    op::charge_build_partition(demand, gpus, 1, 3);
    CHECK(demand == std::array<std::size_t, 3>{30, 303, 0});
  }
  SECTION("an unpinned partition is charged to every GPU")
  {
    op::charge_build_partition(demand, gpus, std::nullopt, 300);
    CHECK(demand == std::array<std::size_t, 3>{300, 300, 300});
  }
  SECTION("a partition placed on a GPU the query does not use is charged to every GPU")
  {
    op::charge_build_partition(demand, gpus, 7, 3);
    CHECK(demand == std::array<std::size_t, 3>{3, 3, 3});
  }
  SECTION("a partition that needs nothing charges nothing")
  {
    op::charge_build_partition(demand, gpus, 1, 0);
    CHECK(demand == std::array<std::size_t, 3>{0, 0, 0});
  }
  SECTION("sums saturate")
  {
    auto const huge = std::numeric_limits<std::size_t>::max();
    op::charge_build_partition(demand, gpus, 0, huge);
    op::charge_build_partition(demand, gpus, 1, huge - 1);
    op::charge_build_partition(demand, gpus, 1, 5);
    CHECK(demand == std::array<std::size_t, 3>{huge, huge, 0});
  }
}

TEST_CASE("deciding_gpu names the GPU with the least room once its demand is set aside",
          "[early_probe][unit]")
{
  auto const huge = std::numeric_limits<std::size_t>::max();
  std::array const gpus{gpu_headroom{.used_bytes = 10, .stop_threshold_bytes = 100},
                        gpu_headroom{.used_bytes = 40, .stop_threshold_bytes = 100},
                        gpu_headroom{.used_bytes = 20, .stop_threshold_bytes = 60}};
  using demand = std::array<std::size_t, 3>;

  SECTION("without demand it is the GPU closest to its threshold")
  {
    CHECK(op::deciding_gpu(gpus, demand{0, 0, 0}) == 2);
    CHECK(op::deciding_gpu(gpus, std::span<std::size_t const>{}) == 2);
  }
  SECTION("demand moves the decision to the GPU it leaves the least room on")
  {
    CHECK(op::deciding_gpu(gpus, demand{70, 0, 0}) == 0);
    CHECK(op::deciding_gpu(gpus, demand{0, 21, 0}) == 1);
  }
  SECTION("the first of equals decides")
  {
    CHECK(op::deciding_gpu(gpus, demand{50, 20, 0}) == 0);
    CHECK(op::deciding_gpu(gpus, demand{0, 20, 0}) == 1);
  }
  SECTION("among GPUs that cannot hold their demand it is the one furthest over")
  {
    CHECK(op::deciding_gpu(gpus, demand{100, 90, 0}) == 1);
    CHECK(op::deciding_gpu(gpus, demand{huge, 90, 0}) == 0);
    CHECK(op::deciding_gpu(gpus, demand{5, huge, huge}) == 1);
  }
  SECTION("a GPU already above its threshold decides against one with room left")
  {
    std::array const above{gpu_headroom{.used_bytes = 95, .stop_threshold_bytes = 100},
                           gpu_headroom{.used_bytes = 70, .stop_threshold_bytes = 60}};
    CHECK(op::deciding_gpu(above, std::array<std::size_t, 2>{4, 0}) == 1);
  }
  SECTION("no GPU, no decision")
  {
    CHECK(op::deciding_gpu(std::span<gpu_headroom const>{}, demand{1, 2, 3}) == std::nullopt);
  }
  SECTION("the join is admitted exactly when the deciding GPU can hold its demand")
  {
    for (auto const& charged : {demand{0, 0, 0},
                                demand{90, 60, 40},
                                demand{90, 61, 40},
                                demand{91, 0, 0},
                                demand{0, 0, 41},
                                demand{huge, 0, 0},
                                demand{50, 20, 0}}) {
      auto const decider = op::deciding_gpu(gpus, charged);
      REQUIRE(decider.has_value());
      CAPTURE(charged, *decider);
      CHECK(op::admits_build_progress(gpus, charged) ==
            (charged[*decider] <= gpus[*decider].stop_threshold_bytes - gpus[*decider].used_bytes));
    }
  }
}

TEST_CASE("early_probe_mode spellings round-trip", "[early_probe][unit]")
{
  for (auto const mode :
       {early_probe_mode::off, early_probe_mode::filter_joins, early_probe_mode::all_joins}) {
    CHECK(op::parse_early_probe_mode(op::to_string(mode)) == mode);
  }
  CHECK_FALSE(op::parse_early_probe_mode("on").has_value());
  CHECK_FALSE(op::parse_early_probe_mode("").has_value());
}
