// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "op/scan/paimon/merge_group.hpp"

namespace {
using namespace sirius::op::scan::paimon_parquet;

TEST_CASE("Paimon rejects impossible group counts before checking membership",
          "[paimon_merge_group]")
{
  merge_layout p{{{"a", 1, 0, 0}}, {}};
  REQUIRE_THROWS_WITH(deduplicate_workspace(p, 1), "Missing Paimon merge group");
  p.groups = {{{{0}}}, {{{0}}}};
  REQUIRE_THROWS_WITH(deduplicate_workspace(p, 1), "Missing Paimon merge group");
}

TEST_CASE("Paimon requires complete ordered runs and disjoint groups", "[paimon_merge_group]")
{
  merge_layout p{{{"a", 3, 1, 3}, {"b", 2, 1, 2}, {"c", 1, 1, 1}, {"d", 1, 4, 4}, {"e", 1, 5, 5}},
                 {{{{1, 3}, {0}, {2}}}, {{{4}}}}};
  auto& runs = p.groups.front().runs;
  REQUIRE(deduplicate_workspace(p, 3) > 0);
  REQUIRE_THROWS_AS(deduplicate_workspace(p, 2), std::length_error);
  auto expect_invalid = [&](char const* reason) {
    REQUIRE_THROWS_MATCHES(
      deduplicate_workspace(p, 4), std::invalid_argument, Catch::Matchers::Message(reason));
  };
  SECTION("missing file")
  {
    p.groups.pop_back();
    expect_invalid("Missing Paimon merge input");
  }
  SECTION("repeated despite complete membership")
  {
    runs.push_back({0});
    expect_invalid("Repeated Paimon merge input");
  }
  SECTION("wrong ordinal")
  {
    runs.push_back({9});
    expect_invalid("Invalid Paimon file ordinal");
  }
  SECTION("missing lower bound")
  {
    p.files[0].min_key.reset();
    expect_invalid("Invalid Paimon merge file");
  }
  SECTION("missing upper bound")
  {
    p.files[0].max_key.reset();
    expect_invalid("Invalid Paimon merge file");
  }
  SECTION("inverted bounds")
  {
    p.files[0].min_key = 5;
    expect_invalid("Invalid Paimon merge file");
  }
  SECTION("empty path")
  {
    p.files[3].path.clear();
    expect_invalid("Invalid Paimon merge file");
  }
  SECTION("duplicate identity")
  {
    p.files[3].path = "b";
    expect_invalid("Invalid Paimon merge file");
  }
  SECTION("singleton with distinct endpoints")
  {
    p.files[2].max_key = 2;
    expect_invalid("Impossible Paimon key bounds");
  }
  SECTION("too many distinct keys for the interval")
  {
    p.files[0].row_count = 4;
    expect_invalid("Impossible Paimon key bounds");
  }
  SECTION("missing rows")
  {
    p.files[3].row_count = 0;
    expect_invalid("Invalid Paimon merge file");
  }
  SECTION("empty run")
  {
    runs.emplace_back();
    expect_invalid("Empty Paimon run");
  }
  SECTION("empty group")
  {
    p.groups.emplace_back();
    expect_invalid("Empty Paimon merge group");
  }
  SECTION("disjoint groups out of order")
  {
    std::swap(p.groups[0], p.groups[1]);
    expect_invalid("Overlapping or reversed Paimon groups");
  }
  SECTION("same key split across groups")
  {
    p.files[4].min_key = p.files[4].max_key = 4;
    expect_invalid("Overlapping or reversed Paimon groups");
  }
  SECTION("only a later run of the next group overlaps")
  {
    p.files.push_back({"f", 1, 3, 3});
    p.groups[1].runs.push_back({5});
    expect_invalid("Overlapping or reversed Paimon groups");
  }
  SECTION("file order")
  {
    runs[0] = {3, 1};
    expect_invalid("Unordered Paimon files");
  }
  SECTION("equal adjacent bounds within a run")
  {
    p.files[3].min_key = p.files[3].max_key = 2;
    expect_invalid("Unordered Paimon files");
  }
}

TEST_CASE("Paimon charges both runs even when very few keys overlap", "[paimon_merge_group]")
{
  // Only the shared endpoint can collapse. Charge both decoded populations.
  merge_layout p{{{"a", 1100000, 1, 1100000}, {"b", 1100000, 1100000, 2199999}}, {{{{0}, {1}}}}};
  auto single = deduplicate_workspace(p, 2);
  REQUIRE(single >= 25ULL * 2200000 + 17ULL * 2199999);
  REQUIRE_THROWS_AS(deduplicate_workspace(p, 1), std::length_error);
  p.payload.push_back({merge_field::date});
  auto dated = deduplicate_workspace(p, 2);
  REQUIRE(dated >= single + 2 * 4ULL * 2200000);
  p.payload.back() = {merge_field::decimal64, -2};
  REQUIRE(deduplicate_workspace(p, 2) >= dated + 2 * 4ULL * 2200000);
  p.payload.back().scale = -19;
  REQUIRE_THROWS_AS(deduplicate_workspace(p, 2), std::invalid_argument);
  p.payload.back() = {merge_field::bigint, -1};
  REQUIRE_THROWS_AS(deduplicate_workspace(p, 2), std::invalid_argument);
  p.payload.back() = {static_cast<merge_field::kind>(99)};
  REQUIRE_THROWS_AS(deduplicate_workspace(p, 2), std::invalid_argument);
  p.payload.clear();
  REQUIRE_THROWS_AS(deduplicate_workspace(p, 2), std::invalid_argument);
}

TEST_CASE("Paimon budgets reinsert runs and compacted output separately", "[paimon_merge_group]")
{
  constexpr uint64_t grant = 64ULL * 1024 * 1024;
  merge_layout p{{{"a", 939222, 1, 939222}, {"b", 10000, 1, 10000}, {"c", 100, 1, 100}},
                 {{{{0}, {1}, {2}}}}};
  REQUIRE(deduplicate_workspace(p, 3) <= grant);
  p.files = {{"a", 1398102, 1, 4194304}, {"b", 1398101, 2, 4194302}, {"c", 1398101, 3, 4194303}};
  REQUIRE(deduplicate_workspace(p, 3) > grant);

  // Even a single compacted run needs winners, predicates and output.
  // At row 33 the wide data buffers cross a 256-byte boundary.
  merge_layout compacted{{{"a", 33, 1, 33}}, {{{{0}}}}};
  auto bytes         = deduplicate_workspace(compacted, 1);
  compacted.files[0] = {"a", 32, 1, 32};
  REQUIRE(deduplicate_workspace(compacted, 1) < bytes);
  compacted.files[0] = {"a", 2500000, 1, 2500000};
  REQUIRE(deduplicate_workspace(compacted, 1) > grant);
}

TEST_CASE("Paimon reserves fragmented runs and all live winners", "[paimon_merge_group]")
{
  // Two runs, three files. Each decoded run may have several batches.
  merge_layout p{
    {{"a", 1048576, 1, 1048576},
     {"b", 1048576, 1048577, 2097152},
     {"c", 2097152, std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()}},
    {{{{0, 1}, {2}}}}};
  auto whole   = p;
  whole.files  = {{"ab", 2097152, 1, 2097152}, p.files.back()};
  whole.groups = {{{{0}, {1}}}};
  REQUIRE(deduplicate_workspace(p, 2) == deduplicate_workspace(whole, 2));
  REQUIRE(deduplicate_workspace(p, 2) > 64ULL * 1024 * 1024);
  p.files[2].row_count = std::numeric_limits<int32_t>::max() - 2097152;
  REQUIRE(deduplicate_workspace(p, 2) > 0);
  ++p.files[2].row_count;
  REQUIRE_THROWS_AS(deduplicate_workspace(p, 2), std::length_error);
}
}  // namespace
