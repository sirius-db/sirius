// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "op/scan/paimon/merge_group.hpp"
#ifdef SIRIUS_PAIMON_MOR
#include "op/scan/paimon/paimon_split.hpp"
#endif

namespace {
using namespace sirius::op::scan::paimon_parquet;

template <typename T>
concept accepts_batch_count = requires(merge_layout const& plan, T (*count)(std::size_t)) {
  deduplicate_workspace(plan, 1, count);
};

TEST_CASE("Only valid Paimon groups can decline for capacity", "[paimon_merge_group]")
{
  merge_layout plan{{{"a", INT32_MAX - 1, 1, INT32_MAX - 1}, {"b", 1, 2, 2}}, {{{{0}, {1}}}}};
  REQUIRE(deduplicate_workspace(plan, 2) > 0);
  REQUIRE_THROWS_AS(deduplicate_workspace(plan, 1), merge_capacity_error);
  plan.files[0].row_count = INT32_MAX;
  plan.files[0].max_key   = INT32_MAX;
  REQUIRE_THROWS_AS(deduplicate_workspace(plan, 2), merge_capacity_error);
  SECTION("invalid payload at both limits")
  {
    plan.payload.clear();
    REQUIRE_THROWS_AS(deduplicate_workspace(plan, 1), std::invalid_argument);
  }
  SECTION("bad bounds despite excess rows")
  {
    plan.files[1].max_key = 3;
    REQUIRE_THROWS_AS(deduplicate_workspace(plan, 2), std::invalid_argument);
  }
  SECTION("aggregate row arithmetic overflow is never eligible")
  {
    plan.files[0].row_count = INT64_MAX;
    plan.files[0].max_key   = INT64_MAX;
    REQUIRE_THROWS_AS(deduplicate_workspace(plan, 1), std::overflow_error);
  }
}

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

  // At the same row count a borrowed run skips both merge and unique.
  // Packing independent batches or merging two runs still needs the larger grant.
  merge_layout sorted{{{"a", 500000, 1, 500000}, {"b", 500000, 500001, 1000000}}, {{{{0, 1}}}}};
  auto const borrowed = deduplicate_workspace(sorted, 1);
  REQUIRE(borrowed <= grant);
  REQUIRE(deduplicate_workspace(sorted, 1, [](std::size_t) { return 1; }) > grant);
  sorted.groups.front().runs = {{0}, {1}};
  REQUIRE(deduplicate_workspace(sorted, 2) > grant);

  // Even a single compacted run needs predicates and output.
  // At row 33 the wide data buffers cross a 256-byte boundary.
  merge_layout compacted{{{"a", 33, 1, 33}}, {{{{0}}}}};
  auto bytes         = deduplicate_workspace(compacted, 1);
  compacted.files[0] = {"a", 32, 1, 32};
  REQUIRE(deduplicate_workspace(compacted, 1) < bytes);
  compacted.files[0] = {"a", 2500000, 1, 2500000};
  REQUIRE(deduplicate_workspace(compacted, 1) > grant);
}

#ifdef SIRIUS_PAIMON_MOR
TEST_CASE("Paimon bounds retained layout storage before descriptor conversion",
          "[paimon_merge_group]")
{
  std::string const key(200, 'k'), value(257, 'v');
  append_split split{1,
                     0,
                     0,
                     {{0, key, 0, 0, false},
                      {2147483646, "_SEQUENCE_NUMBER", 0, 0, false},
                      {2147483645, "_VALUE_KIND", 0, 0, false, true},
                      {1, value, 0, 0, true},
                      {1073741823, "_KEY_" + key, 0, 0, false}},
                     {},
                     append_split::eligibility::merge,
                     append_split::mapping::field_ids,
                     4};
  for (int i = 0; i < 8; ++i)
    split.files.push_back({"/" + std::string(1024 + i, 'a'), 128, 1, 0});
  auto const peak = merge_layout_host_bound(split);
  merge_layout plan;
  plan.names = {key, value};
  auto& runs = plan.groups.emplace_back().runs;
  plan.files.reserve(split.files.size());
  runs.reserve(split.files.size());
  for (auto const& f : split.files) {
    runs.push_back({plan.files.size()});
    plan.files.push_back({f.path, 1, 1, 1, f.file_size});
  }
  auto const retained = merge_layout_host_bytes(plan);
  REQUIRE(retained >= sizeof(plan) + key.size() + value.size() + 8 * 1024);
  REQUIRE(peak >=
          retained + 2 * sizeof(std::string) + 8 * (sizeof(std::string_view) + sizeof(uint8_t)));
  // A foreign builder that retains excess capacity must fail reconciliation.
  runs.front().reserve(peak / sizeof(std::size_t) + 1);
  REQUIRE(merge_layout_host_bytes(plan) > peak);
  merge_detail::layout_size bytes;
  REQUIRE_THROWS_AS(bytes.add(UINT64_MAX, 2), std::length_error);
  REQUIRE_THROWS_AS(bytes.text(UINT64_MAX - sizeof(plan)), std::length_error);
}
#endif

TEST_CASE("Paimon covers all winners and their masks before delivery", "[paimon_merge_group]")
{
  // 2049 rows cross both a data boundary and a 256-byte validity mask.
  // The two runs can interleave without collapsing even one row.
  merge_layout plan{{{"a", 1025, 0, 2048}, {"b", 1024, 1, 2047}}, {{{{0}, {1}}}}};
  constexpr uint64_t mask    = 512;
  constexpr uint64_t wide    = 16640 + mask;
  constexpr uint64_t kind    = 2304 + mask;
  constexpr uint64_t visible = 2 * wide;
  constexpr uint64_t winners = visible + kind;
  constexpr uint64_t full    = winners + wide;
  auto const bytes           = deduplicate_workspace(plan, 2);
  // The later delivery copy has its own grant and must not be charged twice.
  REQUIRE(bytes == 8 * 256 + 2 * full + winners);
  REQUIRE(bytes >= winners + visible + 3 * kind);
  // The planner cannot assume a better collapse ratio for identical ranges.
  plan.files[1].min_key = 0;
  plan.files[1].max_key = 2048;
  REQUIRE(deduplicate_workspace(plan, 2) == bytes);
}

TEST_CASE("Paimon charges packing only while interleaved runs compete", "[paimon_merge_group]")
{
  merge_layout p{{{"a", 256, 1, 256},
                  {"b", 256, 257, 512},
                  {"c", 256, 1, 256},
                  {"d", 256, 257, 512},
                  {"e", 256, 1, 256}},
                 {{{{0, 1}, {2, 3}, {4}}}}};
  auto const borrowed = deduplicate_workspace(p, 3);
  auto const batches  = deduplicate_workspace(p, 3, merge_storage::independent_batches);
  std::swap(p.files[1], p.files[2]);
  p.groups[0].runs = {{0, 2}, {1, 3}, {4}};
  // 1024 packed rows, 1280 merged rows. Each mask fits in 256 bytes.
  constexpr uint64_t packed  = 1024 * 25 + 4 * 256;
  constexpr uint64_t winners = 1280 * 17 + 3 * 256;
  REQUIRE(deduplicate_workspace(p, 3) == borrowed - winners + packed + 16 * 1280);
  REQUIRE(batches >= 1280 * 25 + 4 * 256 + 1280 * 4 * 256);
  REQUIRE(deduplicate_workspace(p, 3, merge_storage::independent_batches) == batches);
  p.files.pop_back();
  p.groups[0].runs.pop_back();
  auto const two = deduplicate_workspace(p, 2);
  std::swap(p.files[1], p.files[2]);
  p.groups[0].runs = {{0, 1}, {2, 3}};
  REQUIRE(deduplicate_workspace(p, 2) == two);

  merge_layout large{{{"base", 524288, 1, 524288}, {"delta", 524288, 1, 524288}}, {{{{0}, {1}}}}};
  REQUIRE(deduplicate_workspace(large, 2, [](std::size_t) { return 1; }) ==
          deduplicate_workspace(large, 2));
  REQUIRE(deduplicate_workspace(large, 2, [](std::size_t) { return 2; }) < (96ULL << 20));
  REQUIRE(deduplicate_workspace(large, 2, merge_storage::independent_batches) > (1ULL << 30));
  CHECK(accepts_batch_count<std::size_t>);
  CHECK_FALSE(accepts_batch_count<bool>);
  CHECK_FALSE(accepts_batch_count<double>);
  REQUIRE_THROWS_MATCHES(deduplicate_workspace(large, 2, [](std::size_t) { return 0U; }),
                         std::invalid_argument,
                         Catch::Matchers::Message("Missing Paimon MERGE batch count"));
  REQUIRE_THROWS_MATCHES(
    deduplicate_workspace(large, 2, [](std::size_t i) { return i == 0 ? 1 : 0; }),
    std::invalid_argument,
    Catch::Matchers::Message("Missing Paimon MERGE batch count"));
  REQUIRE_THROWS_MATCHES(deduplicate_workspace(large, 2, [](std::size_t) { return -1; }),
                         std::invalid_argument,
                         Catch::Matchers::Message("Missing Paimon MERGE batch count"));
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

TEST_CASE("Paimon bounds simultaneously live small merge tables", "[paimon_merge_group]")
{
  merge_layout plan;
  plan.decoded_bounds = true;
  auto& runs          = plan.groups.emplace_back().runs;
  for (size_t i = 0; i < 20; ++i) {
    plan.files.push_back({std::to_string(i), 1, {}, {}});
    runs.push_back({i});
  }
  // Even without null masks the ten pairwise outputs need forty buffers.
  REQUIRE(deduplicate_workspace(plan, runs.size()) >= 10 * 4 * 256);
  plan.files.front().min_key = 0;
  REQUIRE_THROWS_AS(deduplicate_workspace(plan, runs.size()), std::invalid_argument);
  plan.files.front().min_key.reset();
  plan.files.back().max_key = 0;
  REQUIRE_THROWS_AS(deduplicate_workspace(plan, runs.size()), std::invalid_argument);
}

TEST_CASE("Paimon retains prior section outputs without accumulating scratch",
          "[paimon_merge_group]")
{
  merge_layout plan{{{"a", 4096, {}, {}}}, {{{{0}}}}};
  plan.decoded_bounds = true;
  plan.payload        = {{merge_field::date}};
  auto one            = deduplicate_workspace(plan, 1);
  plan.files.push_back({"b", 4096, {}, {}});
  plan.groups.push_back({{{1}}});
  REQUIRE(deduplicate_workspace(plan, 1) == one + 4096 * (8 + 4) + 2 * 512);
}

TEST_CASE("Paimon checks the final section concatenation and byte arithmetic",
          "[paimon_merge_group]")
{
  merge_layout plan;
  plan.decoded_bounds = true;
  for (size_t i = 0; i < 32; ++i) {
    plan.files.push_back({std::to_string(i), 1, {}, {}});
    plan.groups.push_back({{{i}}});
  }
  // Each singleton output retains two data and two validity buffers.
  // The final table adds four more buffers plus descriptors for both columns.
  REQUIRE(deduplicate_workspace(plan, 1) == (32 * 4 + 4 + 32 * 2) * 256);
  REQUIRE(merge_detail::add_bytes(1, UINT64_MAX, 0) == 1);
  REQUIRE(merge_detail::add_bytes(1, UINT64_MAX - 1) == UINT64_MAX);
  REQUIRE_THROWS_AS(merge_detail::add_bytes(1, UINT64_MAX), std::length_error);
  REQUIRE_THROWS_AS(merge_detail::add_bytes(0, UINT64_MAX / 2 + 1, 2), std::length_error);
}
