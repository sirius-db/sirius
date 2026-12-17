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
  // Each small allocation rounds to 256 bytes. First group: 3 joined runs
  // (24 allocations), merged columns (8), winners (6). Second group: 16 for
  // winners, predicates and output. The split also retains eight scalar buffers.
  REQUIRE(deduplicate_workspace(p, 3) == (24 + 8 + 6 + 16 + 8) * 256);
  REQUIRE_THROWS_AS(deduplicate_workspace(p, 2), std::length_error);
  SECTION("missing file") { p.groups.pop_back(); }
  SECTION("repeated despite complete membership") { runs.push_back({0}); }
  SECTION("wrong ordinal") { runs[1] = {9}; }
  SECTION("missing lower bound") { p.files[0].min_key.reset(); }
  SECTION("missing upper bound") { p.files[0].max_key.reset(); }
  SECTION("inverted bounds") { p.files[0].min_key = 5; }
  SECTION("empty path") { p.files[3].path.clear(); }
  SECTION("duplicate identity") { p.files[3].path = "b"; }
  SECTION("singleton with distinct endpoints") { p.files[2].max_key = 2; }
  SECTION("too many distinct keys for the interval") { p.files[0].row_count = 4; }
  SECTION("missing rows") { p.files[3].row_count = 0; }
  SECTION("empty run") { runs[0].clear(); }
  SECTION("empty group") { runs.clear(); }
  SECTION("disjoint groups out of order") { std::swap(p.groups[0], p.groups[1]); }
  SECTION("same key split across groups") { p.files[4].min_key = p.files[4].max_key = 4; }
  SECTION("only a later run of the next group overlaps")
  {
    p.files.push_back({"f", 1, 3, 3});
    p.groups[1].runs.push_back({5});
  }
  SECTION("file order") { runs[0] = {3, 1}; }
  SECTION("equal adjacent bounds within a run") { p.files[3].min_key = p.files[3].max_key = 2; }
  REQUIRE_THROWS_AS(deduplicate_workspace(p, 4), std::invalid_argument);
}

TEST_CASE("Paimon charges both runs even when very few keys overlap", "[paimon_merge_group]")
{
  // Only the shared endpoint can collapse. Reserving just the joined and
  // merged inputs would miss nearly 2.2 million three-column winners.
  merge_layout p{{{"a", 1100000, 1, 1100000}, {"b", 1100000, 1100000, 2199999}}, {{{{0}, {1}}}}};
  REQUIRE(deduplicate_workspace(p, 2) >= 50ULL * 2200000 + 17ULL * 2199999);
  REQUIRE_THROWS_AS(deduplicate_workspace(p, 1), std::length_error);

  // Two singleton files still allocate each column and mask independently.
  p.files = {{"a", 1, 1, 1}, {"b", 1, 1, 1}};
  REQUIRE(deduplicate_workspace(p, 2) == (2 * 4 + 4 + 3) * 512 + 2048);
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
  REQUIRE(deduplicate_workspace(compacted, 1) == 4 * (768 + 512) + 2048);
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
  // Per row: two copies of (3 x int64 + int8) and winners (2 x int64 + int8),
  // with 11 validity bits. Four scalars each have data and validity storage.
  REQUIRE(deduplicate_workspace(p, 2) == 4194304ULL * 67 + 11 * 524288 + 2048);
  REQUIRE(deduplicate_workspace(p, 2) > 64ULL * 1024 * 1024);
  p.files[2].row_count = std::numeric_limits<int32_t>::max() - 2097152;
  REQUIRE(deduplicate_workspace(p, 2) > 0);
  ++p.files[2].row_count;
  REQUIRE_THROWS_AS(deduplicate_workspace(p, 2), std::length_error);
}
}  // namespace
