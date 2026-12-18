// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/paimon/append_group.hpp"

#include <catch.hpp>

#include <string>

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
  SECTION("missing snapshot") { split.snapshot_id = 0; }
  SECTION("negative schema even when all files agree")
  {
    split.schema_id = -1;
    for (auto& f : split.files)
      f.schema_id = split.schema_id;
  }
  SECTION("no files") { split.files.clear(); }
  SECTION("field ID") { split.fields[0].id = 1; }
  SECTION("name") { split.fields[0].name = "key"; }
  SECTION("scale") { split.fields[0].scale = 13; }
  SECTION("schema") { split.files[1].schema_id = 3; }
  SECTION("no rows") { split.files.back().row_count = 0; }
  SECTION("shorter than a Parquet envelope") { split.files.back().file_size = 11; }
  SECTION("embedded NUL") { split.files.back().path = std::string("/a\0b", 4); }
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

TEST_CASE("Paimon append sizes consecutive groups for the projection and available grant",
          "[scan][paimon_append][paimon_append_host]")
{
  constexpr uint64_t mib = 1 << 20;
  std::vector<file> files;
  for (int i = 0; i < 8; ++i)
    files.push_back({"/p/" + std::to_string(i), 2500000, 187500, 4});
  group_limits limits{8, 32 * mib, 32 * mib, 128 * mib, 2 * mib, 64 * mib};
  // Two projected columns hit the footer budget first. Five hit the device budget.
  REQUIRE(next_group(files, 2, limits).files == 7);
  auto first = next_group(files, 5, limits);
  REQUIRE(first.files == 6);
  auto tail = next_group(std::span{files}.subspan(first.files), 5, limits);
  REQUIRE(tail.files == 2);
  REQUIRE(first.rows + tail.rows == 1500000);
  limits.host_bytes *= 2;
  limits.device_bytes *= 2;
  REQUIRE(next_group(files, 5, limits).files == files.size());

  // Row 2049 needs another 256 bytes each for data and validity per column.
  auto remaining         = std::span{files}.last(2);
  remaining[0].row_count = 2048;
  remaining[1].row_count = 1;
  limits.device_bytes    = limits.workspace_bytes + 5000000 + 2 * (16640 + 512);
  auto both              = next_group(remaining, 2, limits);
  REQUIRE(both.files == 2);
  REQUIRE(both.rows == 2049);
  REQUIRE(both.device_bytes == limits.device_bytes);
  --limits.device_bytes;
  auto one = next_group(remaining, 2, limits);
  REQUIRE(one.files == 1);
  REQUIRE(one.rows == 2048);
  REQUIRE(one.device_bytes == limits.workspace_bytes + 2500000 + 2 * (16384 + 256));
}

TEST_CASE("Paimon append rejects impossible expansion before reservation",
          "[scan][paimon_append][paimon_append_host]")
{
  auto f   = example().files;
  auto max = std::numeric_limits<uint64_t>::max();
  group_limits limits{3, max, max, max, 32, 512};
  SECTION("empty remainder") { REQUIRE(next_group({}, 1, limits).files == 0); }
  SECTION("invalid dimensions")
  {
    std::size_t columns = 1;
    SECTION("no projection") { columns = 0; }
    SECTION("no workspace") { limits.workspace_bytes = 0; }
    SECTION("no footer budget") { limits.footer_bytes_per_file = 0; }
    SECTION("no rows") { f[0].row_count = 0; }
    SECTION("no bytes") { f[0].file_size = 0; }
    REQUIRE_THROWS_AS(next_group(f, columns, limits), std::invalid_argument);
  }
  SECTION("reject before unsigned budget subtraction")
  {
    auto const bytes = static_cast<uint64_t>(f[0].file_size);
    SECTION("host staging") { limits.host_bytes = bytes - 1; }
    SECTION("device staging") { limits.device_bytes = bytes - 1; }
    SECTION("workspace") { limits.device_bytes = bytes + limits.workspace_bytes - 1; }
    REQUIRE_THROWS_AS(next_group(f, 1, limits), std::length_error);
  }
  SECTION("column and row overflow")
  {
    REQUIRE_THROWS_AS(next_group(f, max, limits), std::length_error);
    f[0].row_count = std::numeric_limits<int32_t>::max();
    REQUIRE(next_group(f, 1, limits).files == 1);
    ++f[0].row_count;
    REQUIRE_THROWS_AS(next_group(f, 1, limits), std::length_error);
  }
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
  SECTION("negative field ID") { s.fields.back().id = -1; }
  SECTION("empty name") { s.fields.back().name.clear(); }
  SECTION("nested name") { s.fields.back().name = "a.b"; }
  SECTION("precision below DECIMAL64") { s.fields.back().precision = 9; }
  SECTION("precision above DECIMAL64") { s.fields.back().precision = 19; }
  SECTION("negative scale") { s.fields.back().scale = -1; }
  REQUIRE_THROWS_AS(validate(s), std::invalid_argument);
}

TEST_CASE("Paimon scheduled splits must describe one authorized input",
          "[scan][paimon_append][paimon_append_host][paimon_append_schedule]")
{
  auto first = std::make_shared<append_split>(example());
  auto next  = std::make_shared<append_split>(*first);
  next->split_index++;
  next->files = {{"/p/d", 45, 1, 4}};
  std::vector<std::shared_ptr<append_split const>> splits{first, next};
  REQUIRE_NOTHROW(validate_input(splits));
  SECTION("missing input") { splits.clear(); }
  SECTION("missing split") { splits.back().reset(); }
  SECTION("unproven second split") { next->admission = append_split::eligibility::unknown; }
  SECTION("snapshot") { ++next->snapshot_id; }
  SECTION("schema")
  {
    ++next->schema_id;
    ++next->files.front().schema_id;
  }
  SECTION("mapping") { next->binding = append_split::mapping::same_schema_names; }
  SECTION("field order") { std::swap(next->fields[0], next->fields[1]); }
  SECTION("projection") { next->projection_count = 1; }
  SECTION("split alias") { next->split_index = first->split_index; }
  SECTION("file alias") { next->files.front() = first->files.back(); }
  REQUIRE_THROWS_AS(validate_input(splits), std::invalid_argument);
}

TEST_CASE("Paimon rejects an oversized later file before the first grant",
          "[scan][paimon_append][paimon_append_host][paimon_append_schedule]")
{
  auto split = std::make_shared<append_split>(example());
  std::vector<std::shared_ptr<append_split const>> splits{split};
  group_limits limits{1, 110, 142, 1646, 32, 512};
  REQUIRE_NOTHROW(validate_input(splits, limits));
  SECTION("same split") { split->files.back().file_size = 111; }
  SECTION("later split")
  {
    auto tail = std::make_shared<append_split>(*split);
    tail->split_index++;
    tail->files = {{"/p/d", 90, 33, 4}};
    splits.push_back(tail);
  }
  REQUIRE_THROWS_AS(validate_input(splits, limits), std::length_error);
}
