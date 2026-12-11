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
#include <span>
#include <stdexcept>
#include <vector>

namespace {
using sirius::op::detail::union_plan;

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
  std::size_t contributing_islands = 0;
  for (std::size_t position = 0; position < plan.islands.size(); ++position) {
    auto const& entry = plan.islands[position];
    expect(!entry.members.empty());
    if (entry.members.empty()) { continue; }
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
