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
#include "op/dynamic_filter/detail/union_plan.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
using sirius::op::detail::plan_union_chunks;
using sirius::op::detail::union_chunk;
using sirius::op::detail::union_chunk_plan;
using sirius::op::detail::union_plan;
using sirius::op::detail::union_schedule;
using sirius::op::detail::union_shape;

constexpr std::size_t kib = std::size_t{1} << 10;
constexpr std::size_t mib = std::size_t{1} << 20;

constexpr std::size_t max_members = 8;

struct plan_case {
  std::array<std::uint8_t, max_members> ids;
  std::array<bool, max_members> contributed;
  std::size_t members;
  std::size_t root;
};

/// Calls `visit` for every grouping of up to `max_members` members into islands, every set of
/// contributing members and every root.
template <class Visit>
void for_each_case(Visit&& visit)
{
  for (std::size_t members = 1; members <= max_members; ++members) {
    // Restricted growth strings enumerate each set partition once.
    std::array<std::uint8_t, max_members> ids{};
    for (;;) {
      for (unsigned mask = 0; mask < (1U << members); ++mask) {
        plan_case current{ids, {}, members, 0};
        for (std::size_t member = 0; member < members; ++member) {
          current.contributed[member] = (mask >> member & 1U) != 0;
        }
        for (current.root = 0; current.root < members; ++current.root) {
          visit(current);
        }
      }
      auto position = members;
      while (position-- > 1) {
        auto const limit = *std::max_element(ids.begin(), ids.begin() + position) + 1;
        if (ids[position] < limit) {
          ++ids[position];
          std::fill(ids.begin() + position + 1, ids.begin() + members, std::uint8_t{0});
          break;
        }
      }
      if (position == 0 || members == 1) { break; }
    }
  }
}

/// Counts the roles of `plan` that break a rule `union_plan::make` documents.
std::size_t violations(plan_case const& input, union_plan const& plan)
{
  std::size_t broken = 0;
  auto const expect  = [&](bool holds) { broken += holds ? 0 : 1; };
  std::array<int, max_members> seen{};
  std::size_t contributing_islands  = 0;
  std::size_t max_members_in_island = 0;
  for (std::size_t position = 0; position < plan.islands.size(); ++position) {
    auto const& entry = plan.islands[position];
    expect(!entry.members.empty());
    if (entry.members.empty()) { continue; }
    max_members_in_island          = std::max(max_members_in_island, entry.members.size());
    auto const id                  = input.ids[entry.members.front()];
    bool any                       = false;
    std::size_t first              = input.members;
    std::size_t first_contributing = input.members;
    for (std::size_t member = 0; member < input.members; ++member) {
      if (input.ids[member] != id) { continue; }
      first = std::min(first, member);
      if (input.contributed[member]) {
        first_contributing = std::min(first_contributing, member);
        any                = true;
      }
    }
    contributing_islands += any ? 1 : 0;
    expect(entry.contributes() == any);
    if (position == 0) {
      expect(entry.members.front() == input.root);
    } else {
      expect(id != input.ids[input.root]);
      expect(entry.members.front() == (any ? first_contributing : first));
    }
    expect(std::ranges::is_sorted(std::span{entry.members}.subspan(1)));
    expect(std::ranges::is_sorted(entry.contributors));
    std::vector<std::vector<std::uint8_t>> sources_by_pos;
    sources_by_pos.reserve(entry.members.size());
    for (auto const member : entry.members) {
      ++seen[member];
      expect(input.ids[member] == id);
      auto const is_contributor =
        std::ranges::find(entry.contributors, member) != entry.contributors.end();
      expect(is_contributor == input.contributed[member]);
      auto const sources = entry.sources_for(member);
      expect(sources.size() == entry.contributors.size() - (is_contributor ? 1 : 0));
      expect(std::ranges::find(sources, member) == sources.end());
      // `sources` must be a permutation of `entry.contributors \ {member}`.
      auto sorted = sources;
      std::ranges::sort(sorted);
      std::vector<std::uint8_t> expected_sources;
      expected_sources.reserve(entry.contributors.size());
      for (auto const contributor : entry.contributors) {
        if (contributor != member) { expected_sources.push_back(contributor); }
      }
      expect(sorted == expected_sources);
      sources_by_pos.push_back(sources);
    }
    // Wave-level invariants across all chunk owners in this island:
    // 1. Contributing owners pull from distinct contributors in every step (`step < C - 1`).
    // 2. Across all owners (contributing + non-contributing), pull counts per contributor in each
    //    wave differ by at most 1 (so when all members contribute, every wave is strictly 1-to-1).
    auto const contributor_count = entry.contributors.size();
    for (std::size_t step = 0; step < contributor_count; ++step) {
      std::array<std::size_t, max_members> contrib_pulls{};
      std::array<std::size_t, max_members> total_pulls{};
      for (std::size_t pos = 0; pos < entry.members.size(); ++pos) {
        if (step >= sources_by_pos[pos].size()) { continue; }
        auto const src = sources_by_pos[pos][step];
        ++total_pulls[src];
        if (input.contributed[entry.members[pos]]) { ++contrib_pulls[src]; }
      }
      std::size_t min_total = entry.members.size();
      std::size_t max_total = 0;
      for (auto const contributor : entry.contributors) {
        if (step + 1 < contributor_count) { expect(contrib_pulls[contributor] == 1); }
        min_total = std::min(min_total, total_pulls[contributor]);
        max_total = std::max(max_total, total_pulls[contributor]);
      }
      expect(max_total - min_total <= 1);
    }
    for (std::size_t total : {std::size_t{0}, std::size_t{1}, std::size_t{3}, std::size_t{10}}) {
      std::size_t sum = 0;
      for (std::size_t at = 0; at < entry.members.size(); ++at) {
        sum += entry.owned_chunks(at, total);
      }
      expect(sum == total);
      expect(entry.owned_chunks(entry.members.size(), total) == 0);
      expect(entry.owned_chunks(entry.members.size() + 5, total) == 0);
      for (std::size_t chunk = 0; chunk < total; ++chunk) {
        expect(entry.owner(chunk) == entry.members[chunk % entry.members.size()]);
      }
    }
  }
  for (std::size_t member = 0; member < max_members; ++member) {
    expect(seen[member] == (member < input.members ? 1 : 0));
  }
  auto const distinct = static_cast<std::size_t>(
                          *std::max_element(input.ids.begin(), input.ids.begin() + input.members)) +
                        1;
  expect(plan.islands.size() == distinct);
  expect(plan.inputs() == contributing_islands);
  expect(plan.crosses_host() == (distinct >= 2 && contributing_islands >= 1));
  expect(plan.moves_nothing() == (contributing_islands == 0 || input.members == 1));
  std::size_t total_contributors = 0;
  std::uint8_t last_contributor  = 0;
  for (std::size_t member = 0; member < input.members; ++member) {
    if (input.contributed[member]) {
      ++total_contributors;
      last_contributor = static_cast<std::uint8_t>(member);
    }
  }
  expect(plan.sole_contributor() ==
         (total_contributors == 1 ? std::optional<std::uint8_t>{last_contributor} : std::nullopt));
  expect(plan.max_island_members() == max_members_in_island);
  auto const expected_schedule = [&]() {
    if (contributing_islands == 0 || input.members == 1) { return union_schedule::NO_OP; }
    if (distinct == 1) { return union_schedule::SINGLE_ISLAND; }
    if (total_contributors == 1) { return union_schedule::SOLE_CONTRIBUTOR_BROADCAST; }
    return union_schedule::MULTI_ISLAND;
  }();
  expect(plan.schedule() == expected_schedule);
  return broken;
}
}  // namespace

TEST_CASE("union_plan assigns every member one island position and chunk ownership rule",
          "[dynamic_filter][union_plan]")
{
  std::size_t cases  = 0;
  std::size_t broken = 0;
  for_each_case([&](plan_case const& input) {
    ++cases;
    auto const plan = union_plan::make(
      {input.ids.data(), input.members}, {input.contributed.data(), input.members}, input.root);
    broken += violations(input, plan);
  });
  // Bell numbers 1, 2, 5, 15, 52, 203, 877, 4140, times contribution masks and roots.
  CHECK(cases == 1 * 2 * 1 + 2 * 4 * 2 + 5 * 8 * 3 + 15 * 16 * 4 + 52 * 32 * 5 + 203 * 64 * 6 +
                   877 * 128 * 7 + 4140 * 256 * 8);
  CHECK(broken == 0);
}

TEST_CASE("union_plan::split turns one island into single-member islands and keeps the others",
          "[dynamic_filter][union_plan]")
{
  std::size_t broken = 0;
  auto const expect  = [&](bool holds) { broken += holds ? 0 : 1; };
  auto const same    = [](union_plan::island const& left, union_plan::island const& right) {
    return left.members == right.members && left.contributors == right.contributors;
  };
  for_each_case([&](plan_case const& input) {
    // Splitting is exercised up to 6 members; larger cases add no new shape.
    if (input.members > 6) { return; }
    auto const plan = union_plan::make(
      {input.ids.data(), input.members}, {input.contributed.data(), input.members}, input.root);
    for (std::size_t index = 0; index < plan.islands.size(); ++index) {
      auto const& pieces = plan.islands[index].members;
      auto const divided = plan.split(index);
      expect(divided.islands.size() == plan.islands.size() + pieces.size() - 1);
      if (divided.islands.size() != plan.islands.size() + pieces.size() - 1) { continue; }
      for (std::size_t position = 0; position < index; ++position) {
        expect(same(divided.islands[position], plan.islands[position]));
      }
      for (std::size_t piece = 0; piece < pieces.size(); ++piece) {
        auto const& single = divided.islands[index + piece];
        auto const member  = pieces[piece];
        expect(single.members == std::vector<std::uint8_t>{member});
        expect(single.contributors == (input.contributed[member] ? std::vector<std::uint8_t>{member}
                                                                 : std::vector<std::uint8_t>{}));
      }
      for (std::size_t position = index + 1; position < plan.islands.size(); ++position) {
        expect(same(divided.islands[position + pieces.size() - 1], plan.islands[position]));
      }
      expect(divided.islands.front().members.front() == input.root);
    }
  });
  CHECK(broken == 0);
}

TEST_CASE("union_plan::make rejects inconsistent members", "[dynamic_filter][union_plan]")
{
  std::array<std::uint8_t, 2> const ids{0, 1};
  std::array<bool, 2> const contributed{true, false};
  CHECK_THROWS_AS(union_plan::make(ids, contributed, 2), std::invalid_argument);
  CHECK_THROWS_AS(union_plan::make(ids, std::span{contributed}.first(1), 0), std::invalid_argument);
  CHECK_THROWS_AS(union_plan::make({}, {}, 0), std::invalid_argument);
}

TEST_CASE("union_plan orders members and counts inputs on the measured machine shapes",
          "[dynamic_filter][union_plan]")
{
  std::array<bool, 4> const all{true, true, true, true};
  std::array<bool, 4> const root_only{true, false, false, false};
  std::array<std::uint8_t, 4> const pairs{0, 0, 1, 1};
  std::array<std::uint8_t, 4> const singles{0, 1, 2, 3};
  std::array<std::uint8_t, 4> const full{0, 0, 0, 0};

  auto plan = union_plan::make(pairs, all, 0);
  CHECK(plan.inputs() == 2);
  CHECK(plan.crosses_host());
  CHECK(plan.islands[0].members == std::vector<std::uint8_t>{0, 1});
  CHECK(plan.islands[1].members == std::vector<std::uint8_t>{2, 3});

  plan = union_plan::make(pairs, root_only, 0);
  CHECK(plan.inputs() == 1);
  CHECK(plan.crosses_host());
  CHECK(plan.islands[0].contributes());
  CHECK_FALSE(plan.islands[1].contributes());

  plan = union_plan::make(singles, all, 0);
  CHECK(plan.inputs() == 4);
  CHECK(plan.crosses_host());

  plan = union_plan::make(full, all, 2);
  CHECK_FALSE(plan.crosses_host());
  CHECK(plan.islands.front().members == std::vector<std::uint8_t>{2, 0, 1, 3});
  CHECK(plan.islands.front().owned_chunks(4, 10) == 0);

  // Sparse contributors on a 4-GPU island balance pulls evenly across contributors on every step,
  // whether contributors are adjacent ({0, 1}) or strided ({0, 2}).
  for (auto const& sparse : {std::array<bool, 4>{true, true, false, false},
                             std::array<bool, 4>{true, false, true, false}}) {
    auto const sparse_plan = union_plan::make(full, sparse, 0);
    auto const& island     = sparse_plan.islands.front();
    std::array<std::size_t, 4> wave0{};
    std::array<std::size_t, 4> wave1{};
    for (auto const member : island.members) {
      auto const sources = island.sources_for(member);
      REQUIRE(!sources.empty());
      ++wave0[sources[0]];
      if (sources.size() > 1) { ++wave1[sources[1]]; }
    }
    for (auto const contributor : island.contributors) {
      CHECK(wave0[contributor] == 2);
      CHECK(wave1[contributor] == 1);
    }
  }
}

TEST_CASE("union_plan classifies schedules across all 16 4-GPU masks and topologies",
          "[dynamic_filter][union_plan]")
{
  auto const mask_from = [](unsigned bits) {
    std::array<bool, 4> contributed{};
    for (std::size_t member = 0; member < 4; ++member) {
      contributed[member] = ((bits >> member) & 1U) != 0U;
    }
    return contributed;
  };

  // Default-constructed empty plan.
  union_plan const empty_plan{};
  CHECK(empty_plan.max_island_members() == 0);
  CHECK(empty_plan.schedule() == union_schedule::NO_OP);

  // Single-GPU topology is always NO_OP.
  std::array<std::uint8_t, 1> const single_gpu{0};
  for (bool const contrib : {false, true}) {
    std::array<bool, 1> const contributed{contrib};
    auto const plan = union_plan::make(single_gpu, contributed, 0);
    CHECK(plan.max_island_members() == 1);
    CHECK(plan.schedule() == union_schedule::NO_OP);
  }

  // 4-GPU 2-island pairs {0, 0, 1, 1}: verify every one of the 16 masks across all roots.
  std::array<std::uint8_t, 4> const pairs{0, 0, 1, 1};
  std::array<union_schedule, 16> const expected_pairs{
    union_schedule::NO_OP,                       // 0b0000
    union_schedule::SOLE_CONTRIBUTOR_BROADCAST,  // 0b0001
    union_schedule::SOLE_CONTRIBUTOR_BROADCAST,  // 0b0010
    union_schedule::MULTI_ISLAND,                // 0b0011
    union_schedule::SOLE_CONTRIBUTOR_BROADCAST,  // 0b0100
    union_schedule::MULTI_ISLAND,                // 0b0101
    union_schedule::MULTI_ISLAND,                // 0b0110
    union_schedule::MULTI_ISLAND,                // 0b0111
    union_schedule::SOLE_CONTRIBUTOR_BROADCAST,  // 0b1000
    union_schedule::MULTI_ISLAND,                // 0b1001
    union_schedule::MULTI_ISLAND,                // 0b1010
    union_schedule::MULTI_ISLAND,                // 0b1011
    union_schedule::MULTI_ISLAND,                // 0b1100
    union_schedule::MULTI_ISLAND,                // 0b1101
    union_schedule::MULTI_ISLAND,                // 0b1110
    union_schedule::MULTI_ISLAND,                // 0b1111
  };
  for (unsigned mask = 0; mask < 16; ++mask) {
    auto const contributed = mask_from(mask);
    for (std::size_t root = 0; root < 4; ++root) {
      auto const plan = union_plan::make(pairs, contributed, root);
      CHECK(plan.max_island_members() == 2);
      CHECK(plan.schedule() == expected_pairs[mask]);
    }
  }

  // 4-GPU singletons {0, 1, 2, 3}: 0 -> NO_OP, 1 contributor -> SOLE_CONTRIBUTOR_BROADCAST,
  // >= 2 contributors -> MULTI_ISLAND (max_island_members == 1, no intra-island P2P).
  std::array<std::uint8_t, 4> const singles{0, 1, 2, 3};
  for (unsigned mask = 0; mask < 16; ++mask) {
    auto const contributed = mask_from(mask);
    auto const popcount    = static_cast<unsigned>(std::ranges::count(contributed, true));
    auto const expected    = popcount == 0   ? union_schedule::NO_OP
                             : popcount == 1 ? union_schedule::SOLE_CONTRIBUTOR_BROADCAST
                                             : union_schedule::MULTI_ISLAND;
    auto const plan        = union_plan::make(singles, contributed, 0);
    CHECK(plan.max_island_members() == 1);
    CHECK(plan.schedule() == expected);
  }

  // 4-GPU single island {0, 0, 0, 0}: 0 -> NO_OP, all others -> SINGLE_ISLAND.
  std::array<std::uint8_t, 4> const full{0, 0, 0, 0};
  for (unsigned mask = 0; mask < 16; ++mask) {
    auto const contributed = mask_from(mask);
    auto const plan        = union_plan::make(full, contributed, 0);
    CHECK(plan.max_island_members() == 4);
    CHECK(plan.schedule() == (mask == 0 ? union_schedule::NO_OP : union_schedule::SINGLE_ISLAND));
  }

  // Asymmetric 3+1 topology {0, 0, 0, 1}: verify max_island_members() and schedule().
  std::array<std::uint8_t, 4> const three_plus_one{0, 0, 0, 1};
  {
    auto const plan = union_plan::make(three_plus_one, mask_from(0b0010), 0);
    CHECK(plan.max_island_members() == 3);
    CHECK(plan.sole_contributor() == std::optional<std::uint8_t>{1});
    CHECK(plan.schedule() == union_schedule::SOLE_CONTRIBUTOR_BROADCAST);
  }
  {
    auto const plan = union_plan::make(three_plus_one, mask_from(0b1010), 0);
    CHECK(plan.max_island_members() == 3);
    CHECK(plan.sole_contributor() == std::nullopt);
    CHECK(plan.schedule() == union_schedule::MULTI_ISLAND);
  }
  {
    auto const plan = union_plan::make(three_plus_one, mask_from(0b0110), 0);
    CHECK(plan.max_island_members() == 3);
    CHECK(plan.sole_contributor() == std::nullopt);
    CHECK(plan.schedule() == union_schedule::MULTI_ISLAND);
  }
  {
    auto const plan = union_plan::make(three_plus_one, mask_from(0b1110), 0);
    CHECK(plan.max_island_members() == 3);
    CHECK(plan.sole_contributor() == std::nullopt);
    CHECK(plan.schedule() == union_schedule::MULTI_ISLAND);
  }
}

namespace {

void check_chunk_plan_invariants(std::span<union_shape const> shapes,
                                 union_chunk_plan const& plan,
                                 bool allow_coalesce)
{
  std::size_t expected_total = 0;
  for (auto const& shape : shapes) {
    expected_total += shape.bytes;
  }
  CHECK(plan.total_bytes == expected_total);
  if (!allow_coalesce) { CHECK_FALSE(plan.coalesced); }

  std::size_t max_chunk_bytes = 0;
  std::vector<std::size_t> cursor(shapes.size(), 0);
  std::size_t prev_array = 0;
  for (auto const& chunk : plan.chunks) {
    REQUIRE(chunk.array < shapes.size());
    CHECK(chunk.array >= prev_array);
    prev_array = chunk.array;
    CHECK(chunk.bytes > 0);
    CHECK(chunk.offset % 16 == 0);
    CHECK(chunk.bytes % 16 == 0);
    CHECK(chunk.offset == cursor[chunk.array]);
    cursor[chunk.array] += chunk.bytes;
    CHECK(cursor[chunk.array] <= shapes[chunk.array].bytes);
    max_chunk_bytes = std::max(max_chunk_bytes, chunk.bytes);
    if (!plan.coalesced) { CHECK(chunk.bytes <= shapes[chunk.array].chunk_bytes); }
  }
  CHECK(plan.slot_bytes == max_chunk_bytes);
  for (std::size_t array = 0; array < shapes.size(); ++array) {
    CHECK(cursor[array] == shapes[array].bytes);
  }
}

}  // namespace

TEST_CASE("plan_union_chunks handles empty, zero-sized, and tiny shapes unchanged",
          "[dynamic_filter][union_plan]")
{
  {
    auto const plan = plan_union_chunks({}, 2, true);
    check_chunk_plan_invariants({}, plan, true);
    CHECK(plan.chunks.empty());
    CHECK(plan.slot_bytes == 0);
    CHECK(plan.total_bytes == 0);
    CHECK_FALSE(plan.coalesced);
    CHECK_FALSE(plan.subdivided);
  }
  {
    std::array<union_shape, 2> const shapes{union_shape{0, 16}, union_shape{0, 8 * mib}};
    auto const plan = plan_union_chunks(shapes, 2, true);
    check_chunk_plan_invariants(shapes, plan, true);
    CHECK(plan.chunks.empty());
    CHECK(plan.slot_bytes == 0);
    CHECK(plan.total_bytes == 0);
    CHECK_FALSE(plan.coalesced);
    CHECK_FALSE(plan.subdivided);
  }
  {
    std::array<union_shape, 1> const shapes{union_shape{.bytes = 16, .chunk_bytes = 4 * mib}};
    auto const plan = plan_union_chunks(shapes, 2, true);
    check_chunk_plan_invariants(shapes, plan, true);
    CHECK(plan.chunks == std::vector<union_chunk>{{0, 0, 16}});
    CHECK(plan.slot_bytes == 16);
    CHECK_FALSE(plan.coalesced);
    CHECK_FALSE(plan.subdivided);
  }
  {
    std::array<union_shape, 1> const shapes{union_shape{64 * kib, 8 * mib}};
    auto const plan = plan_union_chunks(shapes, 2, true);
    check_chunk_plan_invariants(shapes, plan, true);
    CHECK(plan.chunks == std::vector<union_chunk>{{0, 0, 64 * kib}});
    CHECK(plan.slot_bytes == 64 * kib);
    CHECK_FALSE(plan.coalesced);
    CHECK_FALSE(plan.subdivided);
  }
}

TEST_CASE(
  "plan_union_chunks subdivides medium-small payloads toward 2*M chunks down to 1 MiB floor",
  "[dynamic_filter][union_plan]")
{
  struct subdivide_case {
    std::size_t bytes;
    std::size_t chunk_bytes;
    std::size_t max_members;
    bool crosses_host;
    std::size_t expected_chunks;
    std::size_t expected_slot;
    bool expected_subdivided;
  };
  std::array<subdivide_case, 11> const cases{{
    {2 * mib, 8 * mib, 2, true, 2, 1 * mib, true},
    {4 * mib, 8 * mib, 2, true, 4, 1 * mib, true},
    {8 * mib, 8 * mib, 2, true, 4, 2 * mib, true},
    {16 * mib, 16 * mib, 2, true, 4, 4 * mib, true},
    {16 * mib, 8 * mib, 2, true, 4, 4 * mib, true},
    {32 * mib, 32 * mib, 2, true, 4, 8 * mib, true},
    {32 * mib, 8 * mib, 2, true, 4, 8 * mib, false},
    {2 * mib, 1 * mib, 2, true, 2, 1 * mib, false},
    // Topology gating: single-GPU (M=1, !crosses_host) does not subdivide; M=1 with crosses_host
    // subdivides toward 2 chunks; single multi-GPU island (M=2, !crosses_host) subdivides toward 4.
    {4 * mib, 8 * mib, 1, false, 1, 4 * mib, false},
    {4 * mib, 8 * mib, 1, true, 2, 2 * mib, true},
    {4 * mib, 8 * mib, 2, false, 4, 1 * mib, true},
  }};
  for (auto const& tc : cases) {
    std::array<union_shape, 1> const shapes{union_shape{tc.bytes, tc.chunk_bytes}};
    auto const plan = plan_union_chunks(shapes, tc.max_members, tc.crosses_host);
    check_chunk_plan_invariants(shapes, plan, true);
    CHECK(plan.chunks.size() == tc.expected_chunks);
    CHECK(plan.slot_bytes == tc.expected_slot);
    CHECK_FALSE(plan.coalesced);
    CHECK(plan.subdivided == tc.expected_subdivided);
  }
}

TEST_CASE("plan_union_chunks coalesces tiny caller chunks on large arrays with fallback",
          "[dynamic_filter][union_plan]")
{
  // 1.25 MiB with 256 KiB chunks: below 8 MiB coalesce threshold and >= 4 chunks -> unchanged.
  {
    std::array<union_shape, 1> const shapes{union_shape{5 * 256 * kib + 32, 256 * kib}};
    auto const plan = plan_union_chunks(shapes, 2, true, /*allow_coalesce=*/true);
    check_chunk_plan_invariants(shapes, plan, true);
    CHECK(plan.chunks.size() == 6);
    CHECK(plan.slot_bytes == 256 * kib);
    CHECK_FALSE(plan.coalesced);
    CHECK_FALSE(plan.subdivided);
  }

  // 8 MiB with 256 KiB chunks, M=2, crosses_host=true:
  // - allow_coalesce=true: coalesces to 8 MiB then subdivides to 4 x 2 MiB.
  // - allow_coalesce=false: preserves 32 x 256 KiB.
  {
    std::array<union_shape, 1> const shapes{union_shape{8 * mib, 256 * kib}};
    auto const coalesced_plan = plan_union_chunks(shapes, 2, true, /*allow_coalesce=*/true);
    check_chunk_plan_invariants(shapes, coalesced_plan, true);
    CHECK(coalesced_plan.chunks.size() == 4);
    CHECK(coalesced_plan.slot_bytes == 2 * mib);
    CHECK(coalesced_plan.coalesced);
    CHECK(coalesced_plan.subdivided);

    auto const fallback_plan = plan_union_chunks(shapes, 2, true, /*allow_coalesce=*/false);
    check_chunk_plan_invariants(shapes, fallback_plan, false);
    CHECK(fallback_plan.chunks.size() == 32);
    CHECK(fallback_plan.slot_bytes == 256 * kib);
    CHECK_FALSE(fallback_plan.coalesced);
    CHECK_FALSE(fallback_plan.subdivided);
  }

  // 1024 MiB with 256 KiB chunks: coalesces to 128 x 8 MiB; fallback keeps 4096 x 256 KiB.
  {
    std::array<union_shape, 1> const shapes{union_shape{1024 * mib, 256 * kib}};
    auto const coalesced_plan = plan_union_chunks(shapes, 2, true, /*allow_coalesce=*/true);
    check_chunk_plan_invariants(shapes, coalesced_plan, true);
    CHECK(coalesced_plan.chunks.size() == 128);
    CHECK(coalesced_plan.slot_bytes == 8 * mib);
    CHECK(coalesced_plan.coalesced);
    CHECK_FALSE(coalesced_plan.subdivided);

    auto const fallback_plan = plan_union_chunks(shapes, 2, true, /*allow_coalesce=*/false);
    check_chunk_plan_invariants(shapes, fallback_plan, false);
    CHECK(fallback_plan.chunks.size() == 4096);
    CHECK(fallback_plan.slot_bytes == 256 * kib);
    CHECK_FALSE(fallback_plan.coalesced);
    CHECK_FALSE(fallback_plan.subdivided);
  }

  // chunk_bytes == 4 MiB is at the threshold (not < 4 MiB), so no coalescing occurs.
  {
    std::array<union_shape, 1> const shapes{union_shape{16 * mib, 4 * mib}};
    auto const plan = plan_union_chunks(shapes, 2, true, /*allow_coalesce=*/true);
    check_chunk_plan_invariants(shapes, plan, true);
    CHECK(plan.chunks.size() == 4);
    CHECK(plan.slot_bytes == 4 * mib);
    CHECK_FALSE(plan.coalesced);
    CHECK_FALSE(plan.subdivided);
  }
}

TEST_CASE("plan_union_chunks handles multi-array mixed sizes and non-16-aligned division rounding",
          "[dynamic_filter][union_plan]")
{
  // Multi-array mixed sizes with zero-sized and tiny arrays interspersed.
  {
    std::array<union_shape, 4> const shapes{
      union_shape{0, 16},
      union_shape{16, 16 * mib},
      union_shape{2 * mib, 16 * mib},
      union_shape{10 * mib, 16 * mib},
    };
    auto const plan = plan_union_chunks(shapes, 2, true);
    check_chunk_plan_invariants(shapes, plan, true);
    CHECK(plan.chunks.size() >= 4);
    CHECK(plan.subdivided);
    CHECK_FALSE(plan.coalesced);
    CHECK(plan.chunks.front() == union_chunk{1, 0, 16});
  }

  // Two 2 MiB arrays with M=2 subdivide evenly to 4 x 1 MiB.
  {
    std::array<union_shape, 2> const shapes{
      union_shape{2 * mib, 8 * mib},
      union_shape{2 * mib, 8 * mib},
    };
    auto const plan = plan_union_chunks(shapes, 2, true);
    check_chunk_plan_invariants(shapes, plan, true);
    CHECK(plan.chunks.size() == 4);
    CHECK(plan.slot_bytes == 1 * mib);
    CHECK(plan.subdivided);
  }

  // Three 1 MiB arrays with M=2 cannot subdivide below the 1 MiB floor -> subdivided=false.
  {
    std::array<union_shape, 3> const shapes{
      union_shape{1 * mib, 8 * mib},
      union_shape{1 * mib, 8 * mib},
      union_shape{1 * mib, 8 * mib},
    };
    auto const plan = plan_union_chunks(shapes, 2, true);
    check_chunk_plan_invariants(shapes, plan, true);
    CHECK(plan.chunks.size() == 3);
    CHECK(plan.slot_bytes == 1 * mib);
    CHECK_FALSE(plan.subdivided);
  }

  // Mixed coalescing: small array stays at 256 KiB, large array coalesces to 8 MiB.
  {
    std::array<union_shape, 2> const shapes{
      union_shape{1 * mib, 256 * kib},
      union_shape{16 * mib, 256 * kib},
    };
    auto const plan = plan_union_chunks(shapes, 2, true, /*allow_coalesce=*/true);
    check_chunk_plan_invariants(shapes, plan, true);
    CHECK(plan.chunks.size() == 6);  // 4 x 256 KiB + 2 x 8 MiB
    CHECK(plan.slot_bytes == 8 * mib);
    CHECK(plan.coalesced);
    CHECK_FALSE(plan.subdivided);
  }

  // Non-16-aligned division rounding across M=2 (target=4) and M=3 (target=6).
  for (std::size_t const bytes :
       {2 * mib + 16, 3 * mib + 32, 4 * mib + 48, 5 * mib + 16, 8 * mib + 16, 15 * mib + 48}) {
    for (std::size_t const max_members : {std::size_t{2}, std::size_t{3}}) {
      std::array<union_shape, 1> const shapes{union_shape{bytes, 32 * mib}};
      auto const plan = plan_union_chunks(shapes, max_members, true);
      check_chunk_plan_invariants(shapes, plan, true);
      CHECK(plan.subdivided);
      CHECK(plan.chunks.size() >= 2);
      if (bytes >= 2 * max_members * mib) { CHECK(plan.chunks.size() == 2 * max_members); }
    }
  }
}

TEST_CASE("plan_union_chunks rejects invalid shapes and guards against overflow",
          "[dynamic_filter][union_plan]")
{
  std::array<union_shape, 1> const zero_chunk{union_shape{16, 0}};
  std::array<union_shape, 1> const unaligned_chunk{union_shape{32, 24}};
  std::array<union_shape, 1> const unaligned_bytes{union_shape{24, 16}};
  CHECK_THROWS_AS(plan_union_chunks(zero_chunk, 2, true), std::invalid_argument);
  CHECK_THROWS_AS(plan_union_chunks(unaligned_chunk, 2, true), std::invalid_argument);
  CHECK_THROWS_AS(plan_union_chunks(unaligned_bytes, 2, true), std::invalid_argument);

  constexpr std::size_t max_aligned = (std::numeric_limits<std::size_t>::max() / 16) * 16;
  std::array<union_shape, 2> const byte_overflow{
    union_shape{max_aligned, max_aligned},
    union_shape{16, 16},
  };
  CHECK_THROWS_AS(plan_union_chunks(byte_overflow, 2, true), std::overflow_error);

  std::array<union_shape, 1> const huge_chunks{union_shape{max_aligned, 16}};
  CHECK_THROWS_AS(plan_union_chunks(huge_chunks, 2, true, /*allow_coalesce=*/false),
                  std::bad_alloc);

  // Near-SIZE_MAX single array subdivides cleanly without wraparound in ceil_div or align_up.
  {
    std::array<union_shape, 1> const near_max{union_shape{max_aligned, max_aligned}};
    auto const plan = plan_union_chunks(near_max, 2, true);
    check_chunk_plan_invariants(near_max, plan, true);
    CHECK(plan.chunks.size() == 4);
    CHECK(plan.subdivided);
    CHECK_FALSE(plan.coalesced);
  }

  // max_island_members == 0 must never divide by zero or subdivide.
  std::array<union_shape, 1> const four_mib{union_shape{4 * mib, 8 * mib}};
  auto const zero_m_plan = plan_union_chunks(four_mib, 0, true);
  check_chunk_plan_invariants(four_mib, zero_m_plan, true);
  CHECK(zero_m_plan.chunks == std::vector<union_chunk>{{0, 0, 4 * mib}});
  CHECK_FALSE(zero_m_plan.subdivided);

  // max_island_members == SIZE_MAX must not overflow 2 * max_island_members.
  auto const huge_m_plan =
    plan_union_chunks(four_mib, std::numeric_limits<std::size_t>::max(), true);
  check_chunk_plan_invariants(four_mib, huge_m_plan, true);
  CHECK(huge_m_plan.chunks.size() == 4);
  CHECK(huge_m_plan.slot_bytes == 1 * mib);
  CHECK(huge_m_plan.subdivided);
}
