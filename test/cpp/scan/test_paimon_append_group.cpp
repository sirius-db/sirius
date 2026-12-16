// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/paimon/append_group.hpp"

#include <catch.hpp>

namespace {
using namespace sirius::op::scan::paimon_parquet;
append_split example()
{
  return {17,
          4,
          9,
          {{7, "price", 12, 2, true}, {1, "key", 0, 0, false}},
          {{"/p/a", 90, 17, 4}, {"/p/b", 110, 11, 4}, {"/p/c", 95, 19, 4}},
          append_split::eligibility::independent_append};
}

TEST_CASE("Paimon append validates independent reads and unambiguous mappings",
          "[scan][paimon_append][paimon_append_host]")
{
  auto split = example();
  REQUIRE_NOTHROW(validate(split));
  SECTION("unproven") { split.admission = append_split::eligibility::unknown; }
  SECTION("field ID") { split.fields[0].id = 1; }
  SECTION("name") { split.fields[0].name = "key"; }
  SECTION("scale") { split.fields[0].scale = 13; }
  SECTION("schema") { split.files[1].schema_id = 3; }
  SECTION("repeated file") { split.files.back().path = split.files.front().path; }
  SECTION("remote") { split.files.back().path = "s3://bucket/a"; }
  REQUIRE_THROWS_AS(validate(split), std::invalid_argument);
}

TEST_CASE("Paimon append groups include staging, masks and workspace at exact limits",
          "[scan][paimon_append][paimon_append_host]")
{
  auto split = example();
  auto& f    = split.files;
  group_limits limits{3, 200, 264, 1736, 32, 512};
  auto g = next_group(f, 2, limits);
  REQUIRE(g.files == 2);
  REQUIRE(g.rows == 28);
  REQUIRE(g.host_bytes == 264);
  REQUIRE(g.device_bytes == 1736);
  REQUIRE(next_group(std::span{f}.subspan(g.files), 2, limits).rows == 19);
  SECTION("compressed") { --limits.compressed_bytes; }
  SECTION("host") { --limits.host_bytes; }
  SECTION("device") { --limits.device_bytes; }
  SECTION("count") { limits.files = 1; }
  REQUIRE(next_group(f, 2, limits).files == 1);
  limits.device_bytes = 1625;
  REQUIRE_THROWS_AS(next_group(f, 2, limits), std::length_error);
}

TEST_CASE("Paimon append rejects impossible expansion before reservation",
          "[scan][paimon_append][paimon_append_host]")
{
  auto f   = example().files;
  auto max = std::numeric_limits<uint64_t>::max();
  group_limits limits{3, max, max, max, 1, 1};
  REQUIRE_THROWS_AS(next_group(f, max, limits), std::length_error);
  f[0].row_count = std::numeric_limits<int32_t>::max();
  REQUIRE(next_group(f, 1, limits).files == 1);
  ++f[0].row_count;
  REQUIRE_THROWS_AS(next_group(f, 1, limits), std::length_error);
}
}  // namespace

TEST_CASE("Paimon append rejects unknown mappings and invalid projection widths",
          "[scan][paimon_append][paimon_append_host]")
{
  auto s             = example();
  s.binding          = append_split::mapping::same_schema_names;
  s.projection_count = 1;
  REQUIRE_NOTHROW(validate(s));
  REQUIRE(s.projection().size() == 1);
  REQUIRE(s.projection().front().id == 7);
  SECTION("unknown mapping") { s.binding = static_cast<append_split::mapping>(2); }
  SECTION("empty") { s.projection_count = 0; }
  SECTION("past end") { s.projection_count = 3; }
  SECTION("collision outside projection") { s.fields.back().name = "price"; }
  REQUIRE_THROWS_AS(validate(s), std::invalid_argument);
}
