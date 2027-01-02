// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/paimon/append_packing.hpp"
#include "op/scan/paimon/append_trace.hpp"
#include "op/scan/paimon/field_mapping.hpp"
#ifdef SIRIUS_PAIMON_DV
#include "op/scan/paimon/paimon_append_plan.hpp"
#endif
#ifdef SIRIUS_PAIMON_MOR
#include "op/scan/paimon/merge_admission.hpp"
#endif

#include <catch.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <unordered_set>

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

TEST_CASE("Paimon trace appends only to regular files", "[scan][paimon_append][paimon_append_host]")
{
  namespace fs = std::filesystem;
  auto dir     = (fs::temp_directory_path() / "paimon-trace-XXXXXX").string();
  REQUIRE(::mkdtemp(dir.data()));
  struct cleanup {
    fs::path path;
    ~cleanup()
    {
      std::error_code ec;
      fs::remove_all(path, ec);
    }
  } tmp{dir};
  auto path = tmp.path / "records";
  auto link = tmp.path / "link";
  auto fifo = tmp.path / "fifo";
  write_records(path.c_str(), "one\n");
  write_records(path.c_str(), "two\nthree\n");
  fs::create_symlink(path, link);
  CHECK_THROWS_AS(write_records(link.c_str(), "extra\n"), std::system_error);
  CHECK(fs::file_size(path) == 14);
  std::ifstream file(path);
  CHECK(std::string(std::istreambuf_iterator<char>(file), {}) == "one\ntwo\nthree\n");
  CHECK_THROWS_AS(write_records("/dev/null", "extra\n"), std::system_error);
  REQUIRE(::mkfifo(fifo.c_str(), 0600) == 0);
  // With a reader open O_NONBLOCK alone is insufficient.
  int const reader = ::open(fifo.c_str(), O_RDONLY | O_NONBLOCK);
  REQUIRE(reader >= 0);
  CHECK_THROWS_AS(write_records(fifo.c_str(), "extra\n"), std::system_error);
  CHECK(::close(reader) == 0);
  CHECK_THROWS_AS(write_records(fifo.c_str(), "extra\n"), std::system_error);
}

TEST_CASE("Paimon admission separates historical schemas with equal projections",
          "[scan][paimon_append][paimon_append_host]")
{
  auto s             = example();
  s.projection_count = 1;
  for (auto& f : s.files)
    f.mapping = {{s.fields.front(), s.fields.front()}};
  s.files.front().schema_id = 3;
  group_limits limits{8, 4096, 4096, 1 << 20, 256, 512};
  REQUIRE_NOTHROW(validate(s));
  REQUIRE(next_group(s.files, 1, limits).files == 1);
  REQUIRE(next_group(std::span{s.files}.subspan(1), 1, limits).files == 2);
}

TEST_CASE("Paimon admission requires field IDs for historical writer mappings",
          "[scan][paimon_append][paimon_append_host][paimon_input_validation]")
{
  auto s    = example();
  s.binding = append_split::mapping::same_schema_names;
  s.fields  = {{0, "a", 0, 0, true}, {1, "b", 0, 0, true}};
  for (auto& f : s.files)
    f.mapping = {{s.fields[0], s.fields[0]}, {s.fields[1], s.fields[1]}};
  REQUIRE_NOTHROW(validate(s));
  auto& last = s.files.back();
  std::swap(std::get<field>(last.mapping[0].from).name, std::get<field>(last.mapping[1].from).name);
  CHECK_THROWS_AS(validate(s), std::invalid_argument);

  s.binding = append_split::mapping::field_ids;
  CHECK_THROWS_AS(validate(s), std::invalid_argument);
  --last.schema_id;
  CHECK_NOTHROW(validate(s));
  s.binding = append_split::mapping::same_schema_names;
  CHECK_THROWS_AS(validate(s), std::invalid_argument);
}

TEST_CASE("Paimon admission validates every branch before row group pruning",
          "[scan][paimon_append][paimon_append_host][paimon_input_validation]")
{
  using op   = filter_node::op;
  using kind = filter_literal::kind;
  auto s     = example();
  auto& hint = s.files.back().pushdown_filter;
  filter_node equal{op::equal, 1, {{kind::bigint, 7}}, {}};
  filter_node prices{op::in_list, 7, {{kind::decimal12, 42}, {kind::decimal12, 43}}, {}};
  hint = filter_node{op::or_op, -1, {}, {equal, prices}};
  REQUIRE_NOTHROW(validate(s));
  hint->children.back().literals.back().type = kind::bigint;
  CHECK_THROWS_AS(validate(s), std::invalid_argument);
  hint->children.back() = filter_node{op::is_null, 7, {}, {}};
  REQUIRE_NOTHROW(validate(s));
  hint->children.front().literals.clear();
  CHECK_THROWS_AS(validate(s), std::invalid_argument);

  for (auto operation : {op::equal, op::in_list, op::not_in_list, op::and_op, op::or_op}) {
    CAPTURE(operation);
    hint = filter_node{operation, 1, {}, {}};
    CHECK_THROWS_AS(validate(s), std::invalid_argument);
  }
  hint = filter_node{op::less_than, 1, {{kind::bigint, 7}, {kind::bigint, 8}}, {}};
  CHECK_THROWS_AS(validate(s), std::invalid_argument);
  hint = equal;
  for (size_t depth = 0; depth < filter_node::max_depth; ++depth)
    hint = filter_node{op::and_op, -1, {}, {*hint}};
  REQUIRE_NOTHROW(validate(s));
  hint = filter_node{op::or_op, -1, {}, {equal, *hint}};
  CHECK_THROWS_AS(validate(s), std::invalid_argument);
  equal.operation = static_cast<op>(255);
  hint            = equal;
  CHECK_THROWS_AS(validate(s), std::invalid_argument);
}

TEST_CASE("Paimon budgets only translatable reader predicates before building device literals",
          "[scan][paimon_append][paimon_append_host]")
{
  using op = filter_node::op;
  std::unordered_set<int32_t> cols{1};
  filter_node list{op::in_list, 1, {{filter_literal::kind::bigint, 1}}, {}};
  filter_node either{op::or_op, -1, {}, {list, {op::is_null, 1, {}, {}}}};
  CHECK(reader_literals(either, cols) == 0);
  CHECK(reader_literals(filter_node{op::and_op, -1, {}, {list, either}}, cols) == 1);
  either.children.back()          = list;
  either.children.back().field_id = 2;
  CHECK(reader_literals(either, cols) == 0);
  cols.insert(2);
  CHECK(reader_literals(either, cols) == 2);
  list.literals.resize(max_reader_literals);
  CHECK(reader_literals(list, cols) == max_reader_literals);
  CHECK(reader_literals(filter_node{op::and_op, -1, {}, {list, either}}, cols) >
        max_reader_literals);
}

TEST_CASE("Paimon rejects empty footer envelopes at admission",
          "[scan][paimon_append][paimon_append_host]")
{
  auto s                    = example();
  s.files.front().file_size = 12;
  CHECK_THROWS_AS(validate(s), std::invalid_argument);
  CHECK_THROWS_AS(footer_allowance(s.files.front(), {}), std::invalid_argument);
  s.files.front().file_size = 13;
  group_limits limits{};
  limits.footer_bytes_per_file = 1;
  CHECK(footer_allowance(s.files.front(), limits) == 1);
}

TEST_CASE("Paimon NULL mappings require unambiguous footer evidence",
          "[scan][paimon_append][paimon_append_host]")
{
  struct column {
    std::string name;
    std::optional<int32_t> field_id;
  };
  file_mapping mapping{{example().fields.front(), null_value{}}};
  std::vector<column> footer{{"price", 5}};
  CHECK(decode_order(mapping, footer, true).empty());
  footer.front().field_id = 7;
  CHECK_THROWS_AS(decode_order(mapping, footer, true), std::invalid_argument);
  footer.front().field_id.reset();
  CHECK_THROWS_AS(decode_order(mapping, footer, false), std::invalid_argument);
  footer.front().name = "other";
  CHECK(decode_order(mapping, footer, false).empty());
}

#ifdef SIRIUS_PAIMON_DV
append_split dv_example()
{
  return {1,
          0,
          0,
          {{0, "k", 0, 0, false},
           {1, "v", 0, 0, true},
           {2147483646, "_SEQUENCE_NUMBER", 0, 0, false},
           {2147483645, "_VALUE_KIND", 0, 0, false, true},
           {1073741823, "_KEY_k", 0, 0, false}},
          {{"/a", 1024, 1, 0}, {"/b", 1024, 1, 0}},
          append_split::eligibility::raw_dv,
          append_split::mapping::field_ids,
          2};
}

TEST_CASE("Paimon binds DV scratch per original file before registration",
          "[scan][paimon_append][paimon_append_host]")
{
  namespace scan = sirius::op::scan;
  auto split     = dv_example();
  std::vector<std::string> paths;
  std::vector<std::pair<size_t, size_t>> seen;
  auto scratch = [&](size_t index, size_t file) -> uint64_t {
    seen.emplace_back(index, file);
    return index == 0 ? 0 : 60 + file;
  };
  bind_dv_files(split, scratch, 0, paths);
  REQUIRE(paths == std::vector<std::string>{"/a", "/b"});
  split.split_index = 1;
  split.files       = {{"/c", 1024, 1, 0}, {"/d", 1024, 1, 0}};
  try {
    bind_dv_files(split, scratch, 60, paths);
    FAIL("oversized final file accepted");
  } catch (decode_capacity_error const& e) {
    CHECK(std::string{e.what()} == "Paimon DV split 1 file 1 needs 61 bytes, available 60");
  }
  REQUIRE(seen == std::vector<std::pair<size_t, size_t>>{{0, 0}, {0, 1}, {1, 0}, {1, 1}});
  paths.clear();
  bind_dv_files(split, scratch, 61, paths);  // Serial peak, not the sum.
  REQUIRE(paths == std::vector<std::string>{"/c", "/d"});
  auto malformed = [](size_t, size_t) -> uint64_t {
    throw std::invalid_argument("invalid length");
  };
  REQUIRE_THROWS_AS(bind_dv_files(split, malformed, 0, paths), std::invalid_argument);
  // An indexed scan requests at least one byte even with a zero-sized pool.
  paths.clear();
  auto one = [](size_t, size_t) { return uint64_t{1}; };
  REQUIRE_THROWS_AS(bind_dv_files(split, one, 0, paths), decode_capacity_error);
  REQUIRE(paths.empty());
  for (auto reason : {scan::paimon_refusal::limit, scan::paimon_refusal::pressure}) {
    auto fail = [reason](size_t, size_t) -> uint64_t {
      throw scan::paimon_planning_error(reason, "SDK failure");
    };
    try {
      bind_dv_files(split, fail, 0, paths);
      FAIL("lost SDK error");
    } catch (scan::paimon_planning_error const& e) {
      CHECK(e.reason == reason);
      CHECK(std::string_view{e.what()} == "SDK failure");
    }
  }
}

TEST_CASE("Paimon DV distinguishes the minimum grant from compaction headroom",
          "[scan][paimon_append][paimon_append_host]")
{
  constexpr uint64_t mib = 1 << 20;
  auto split             = dv_example();
  // Original compact fixture and the connector's 160 MiB DV workspace.
  auto const large = GENERATE(false, true);
  split.files      = {{"/huge", large ? 16 << 20 : 4096, large ? 1 << 24 : 1000000, 0}};
  auto const& f    = split.files.front();
  auto const bytes = uint64_t(f.file_size);
  group_limits limits{8, bytes, UINT64_MAX, UINT64_MAX, 2 * mib, large ? 160 * mib : mib};
  auto const minimum = next_group(split.files, 2, limits, true).device_bytes;
  auto const scratch = dv_compaction_scratch_bytes(f.row_count);
  auto const retired = limits.workspace_bytes + bytes;
  REQUIRE(scratch > retired);
  auto const sufficient = minimum + (scratch - retired);
  CAPTURE(minimum, sufficient, scratch);
  std::vector<std::string> paths;
  auto bind = [&](uint64_t cap) {
    limits.grant_limit = cap;
    if (large) limits.device_bytes = cap;
    bind_dv_files(split, [](size_t, size_t) { return uint64_t{0}; }, 0, paths, limits);
  };
  REQUIRE_THROWS_AS(bind(minimum - 1), decode_capacity_error);
  for (auto cap : {minimum, sufficient - 1}) {
    try {
      bind(cap);
      FAIL("missing compaction refusal");
    } catch (decode_capacity_error const& e) {
      CHECK(std::string_view{e.what()}.find("compaction scratch") != std::string_view::npos);
    }
  }
  CHECK(paths.empty());
  REQUIRE_NOTHROW(bind(sufficient));
  CHECK(paths == std::vector<std::string>{"/huge"});
}

TEST_CASE("Paimon DV compaction accounts for temporary storage within retired decode space",
          "[scan][paimon_append][paimon_append_host][paimon_dv_scratch_accounting]")
{
  // Observed two-BIGINT temporary MR peaks (each live allocation rounded to
  // 256 B) are lower bounds on what admission must cover, not an upper bound.
  CHECK(dv_compaction_scratch_bytes(0) == 0);
  CHECK(dv_compaction_scratch_bytes(2) >= 1792);
  CHECK(dv_compaction_scratch_bytes(64) >= 1792);
  CHECK(dv_compaction_scratch_bytes(65) >= 2048);
  CHECK(dv_compaction_scratch_bytes(129) >= 2304);
  CHECK(dv_compaction_scratch_bytes(193) >= 2560);
  CHECK_THROWS_AS(dv_compaction_scratch_bytes(UINT64_MAX), std::overflow_error);

  auto split = dv_example();
  for (auto& f : split.files)
    f.row_count = 2;
  group_limits limits{0, 4096, 8192, 1 << 20, 1024, 512};
  auto bind = [&] {
    std::vector<std::string> paths;
    bind_dv_files(split, [](size_t, size_t) { return uint64_t{1}; }, 1, paths, limits);
    return paths.size();
  };
  // 512 B workspace + 1024 B compressed fits decode but not even the
  // observed 1543 B request peak. Each file must be safe on its own.
  REQUIRE(next_group(split.files, 2, limits, true).files == 2);
  CHECK_THROWS_AS(bind(), decode_capacity_error);
  auto const needed = dv_compaction_scratch_bytes(2);
  REQUIRE(needed > 1024);
  limits.workspace_bytes = needed - 1024;
  REQUIRE(bind() == 2);
  auto const both    = next_group(split.files, 2, limits, true);
  limits.grant_limit = both.device_bytes;
  append_progress progress(workload::of(both));
  auto group = choose_group(split,
                            split.files,
                            0,
                            limits,
                            {limits.host_bytes, both.device_bytes, 1},
                            read_layout{{1, 2}},
                            progress);
  CHECK(group.files == 2);
  CHECK(group.device_bytes == both.device_bytes);
  CHECK(dv_compaction_scratch_bytes(group.rows) <= limits.workspace_bytes + group.compressed_bytes);
  --limits.workspace_bytes;
  CHECK_THROWS_AS(bind(), decode_capacity_error);
}
#endif

TEST_CASE("Paimon DV batches cross only whole descriptors in one partition",
          "[scan][paimon_append][paimon_append_host]")
{
  using route = append_split::eligibility;
  read_layout layout{{2, 4}};
  CHECK_FALSE(layout.accepts(1, 2, route::raw_dv));  // [1,3)
  CHECK_FALSE(layout.accepts(1, 3, route::raw_dv));  // [1,4)
  CHECK_FALSE(layout.accepts(0, 3, route::raw_dv));  // [0,3)
  CHECK(layout.accepts(0, 4, route::raw_dv));
  CHECK(layout.accepts(1, 1, route::raw_dv));
  CHECK(layout.accepts(2, 1, route::raw_dv));
  CHECK(layout.accepts(1, 2, route::independent_append));
  layout.partition_breaks = {2};
  CHECK_FALSE(layout.accepts(0, 4, route::raw_dv));
  CHECK_FALSE(layout.accepts(0, 4, route::independent_append));
}

TEST_CASE("Paimon DV protects a large singleton without inflating later small files",
          "[scan][paimon_append][paimon_append_host]")
{
  constexpr uint64_t mib = 1 << 20;
  group_limits limits{0, 1024 * mib, 2048 * mib, 12 * 1024 * mib, 2 * mib, 160 * mib};
  file big{"/big", 500 * mib, 75000001, 0};
  auto large = independent_limits(limits, big, true);
  REQUIRE(large.workspace_bytes == 2 * (75000001ULL * 8 + 9375001));
  REQUIRE(independent_limits(limits, big, false).workspace_bytes == limits.workspace_bytes);
  file small{"/small", 64437664, 9378754, 0};
  REQUIRE(independent_limits(limits, small, true).workspace_bytes == limits.workspace_bytes);
  auto cost         = next_group({&big, 1}, 2, large, true);
  auto tight        = limits;
  tight.grant_limit = next_group({&big, 1}, 2, limits, true).device_bytes;
  REQUIRE(independent_limits(tight, big, true).workspace_bytes == limits.workspace_bytes);
  ++tight.grant_limit;
  REQUIRE(independent_limits(tight, big, true).workspace_bytes == limits.workspace_bytes + 1);
  large.grant_limit = cost.device_bytes;
  REQUIRE(next_group({&big, 1}, 2, large, true).files == 1);
  --large.grant_limit;
  REQUIRE_THROWS_AS(next_group({&big, 1}, 2, large, true), std::length_error);
  auto left = large.workspace_bytes;
  REQUIRE(admit_chunk(75000001ULL * 8, left, false));
  REQUIRE_THROWS_AS(admit_chunk(left + 1, left, false), std::length_error);
}

TEST_CASE("Paimon append validates independent reads and unambiguous mappings",
          "[scan][paimon_append][paimon_append_host]")
{
  auto split = example();
  REQUIRE_NOTHROW(validate(split));
  auto reject = [&](char const* name, auto change) {
    DYNAMIC_SECTION(name)
    {
      change();
      REQUIRE_THROWS_AS(validate(split), std::invalid_argument);
    }
  };
  reject("unproven", [&] { split.admission = append_split::eligibility::unknown; });
  reject("missing snapshot", [&] { split.snapshot_id = 0; });
  reject("negative schema even when all files agree", [&] {
    split.schema_id = -1;
    for (auto& f : split.files)
      f.schema_id = split.schema_id;
  });
  reject("no files", [&] { split.files.clear(); });
  reject("field ID", [&] { split.fields[0].id = 1; });
  reject("name", [&] { split.fields[0].name = "key"; });
  reject("scale", [&] { split.fields[0].scale = 13; });
  reject("schema", [&] { split.files[1].schema_id = 3; });
  reject("no rows", [&] { split.files.back().row_count = 0; });
  reject("shorter than a Parquet envelope", [&] { split.files.back().file_size = 11; });
  reject("embedded NUL", [&] { split.files.back().path = std::string("/a\0b", 4); });
  reject("repeated file", [&] { split.files.back().path = split.files.front().path; });
  reject("remote", [&] { split.files.back().path = "s3://bucket/a"; });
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
  REQUIRE(g.decode_bytes() == 1736);
  REQUIRE(g.delivery_bytes == 1024);
  REQUIRE(g.reduction_bytes == 0);
  REQUIRE(g.device_bytes == 2760);
  SECTION("the singleton host diagnostic includes the DV bitmap")
  {
    auto capped       = limits;
    capped.host_bytes = 124;
    REQUIRE_THROWS_WITH(next_group(f, 2, capped, true),
                        "Paimon file needs 125 host bytes, available 124");
  }
  SECTION("full grant has its own limit")
  {
    auto capped        = limits;
    capped.grant_limit = g.device_bytes;
    REQUIRE(next_group(f, 2, capped).files == 2);
    --capped.grant_limit;
    auto one = next_group(f, 2, capped);
    REQUIRE(one.files == 1);
    capped.grant_limit = one.device_bytes - 1;
    REQUIRE_THROWS_AS(next_group(f, 2, capped), std::length_error);
  }
  REQUIRE(next_group(std::span{f}.subspan(g.files), 2, limits).rows == 19);
  auto check_limit = [&](char const* name, auto change) {
    DYNAMIC_SECTION(name)
    {
      change();
      REQUIRE(next_group(f, 2, limits).files == 1);
      limits.device_bytes = 1625;
      REQUIRE_THROWS_AS(next_group(f, 2, limits), std::length_error);
    }
  };
  check_limit("compressed", [&] { --limits.compressed_bytes; });
  check_limit("host", [&] { --limits.host_bytes; });
  check_limit("device", [&] { --limits.device_bytes; });
  check_limit("local handles", [&] { limits.handle_share = 3; });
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
  REQUIRE(both.decode_bytes() == limits.device_bytes);
  --limits.device_bytes;
  auto one = next_group(remaining, 2, limits);
  REQUIRE(one.files == 1);
  REQUIRE(one.rows == 2048);
  REQUIRE(one.decode_bytes() == limits.workspace_bytes + 2500000 + 2 * (16384 + 256));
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
    auto reject         = [&](char const* name, auto change) {
      DYNAMIC_SECTION(name)
      {
        change();
        REQUIRE_THROWS_AS(next_group(f, columns, limits), std::invalid_argument);
      }
    };
    reject("no projection", [&] { columns = 0; });
    reject("no workspace", [&] { limits.workspace_bytes = 0; });
    reject("no footer budget", [&] { limits.footer_bytes_per_file = 0; });
    reject("no rows", [&] { f[0].row_count = 0; });
    reject("no bytes", [&] { f[0].file_size = 0; });
  }
  SECTION("reject before unsigned budget subtraction")
  {
    auto const bytes = static_cast<uint64_t>(f[0].file_size);
    auto reject      = [&](char const* name, auto change) {
      DYNAMIC_SECTION(name)
      {
        change();
        REQUIRE_THROWS_AS(next_group(f, 1, limits), std::length_error);
      }
    };
    reject("host staging", [&] { limits.host_bytes = bytes - 1; });
    reject("device staging", [&] { limits.device_bytes = bytes - 1; });
    reject("workspace", [&] { limits.device_bytes = bytes + limits.workspace_bytes - 1; });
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
  auto reject = [&](char const* name, auto change) {
    DYNAMIC_SECTION(name)
    {
      change();
      REQUIRE_THROWS_AS(validate(s), std::invalid_argument);
    }
  };
  reject("unknown mapping", [&] { s.binding = static_cast<append_split::mapping>(2); });
  reject("empty", [&] { s.projection_count = 0; });
  reject("past end", [&] { s.projection_count = 3; });
  reject("collision outside projection", [&] { s.fields.back().name = "price"; });
  reject("negative field ID", [&] { s.fields.back().id = -1; });
  reject("empty name", [&] { s.fields.back().name.clear(); });
  reject("nested name", [&] { s.fields.back().name = "a.b"; });
  reject("precision below DECIMAL64", [&] { s.fields.back().precision = 9; });
  reject("precision above DECIMAL64", [&] { s.fields.back().precision = 19; });
  reject("negative scale", [&] { s.fields.back().scale = -1; });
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
  auto reject = [&](char const* name, auto change) {
    DYNAMIC_SECTION(name)
    {
      change();
      REQUIRE_THROWS_AS(validate_input(splits), std::invalid_argument);
    }
  };
  reject("missing input", [&] { splits.clear(); });
  reject("missing split", [&] { splits.back().reset(); });
  reject("unproven second split", [&] { next->admission = append_split::eligibility::unknown; });
  reject("snapshot", [&] { ++next->snapshot_id; });
  reject("schema", [&] {
    ++next->schema_id;
    ++next->files.front().schema_id;
  });
  reject("mapping", [&] { next->binding = append_split::mapping::same_schema_names; });
  reject("field order", [&] { std::swap(next->fields[0], next->fields[1]); });
  reject("projection", [&] { next->projection_count = 1; });
  reject("split alias", [&] { next->split_index = first->split_index; });
  reject("file alias", [&] { next->files.front() = first->files.back(); });
}

size_t packed_width(physical_inputs const& inputs, size_t first)
{
  validate_input(inputs);
  read_layout layout;
  auto packed = pack_append_reads(inputs, layout);
  REQUIRE(packed.size() == 1);
  auto const& split = *packed.front();
  auto files        = std::span{split.files}.subspan(first);
  workload total;
  for (auto const& file : files)
    total.add(file, split.admission == append_split::eligibility::raw_dv);
  append_progress progress(total);
  group_limits limits{0, 1 << 20, 1 << 20, 1 << 20, 32, 512};
  return choose_group(split, files, first, limits, {1 << 20, 1 << 20, 1}, layout, progress).files;
}

TEST_CASE("Paimon MERGE reads metadata and payload before resolving versions",
          "[scan][paimon_append_host][paimon_mor]")
{
  append_split split{1,
                     0,
                     0,
                     {{0, "o_orderkey", 0, 0, false},
                      {2147483646, "_SEQUENCE_NUMBER", 0, 0, false},
                      {2147483645, "_VALUE_KIND", 0, 0, false, true},
                      {1, "o_custkey", 0, 0, true},
                      {1073741823, "_KEY_o_orderkey", 0, 0, false}},
                     {{"/a", 1024, 1, 0}},
                     append_split::eligibility::merge,
                     append_split::mapping::field_ids,
                     4};
  REQUIRE_NOTHROW(validate(split));
  auto reject = [&](char const* name, auto change) {
    DYNAMIC_SECTION(name)
    {
      change();
      REQUIRE_THROWS_AS(validate(split), std::invalid_argument);
    }
  };
  SECTION("key shadow precedes the partition tuple")
  {
    split.fields.push_back({2, "p", 0, 0, false});
    split.partition = {{2, 10}};
    REQUIRE_NOTHROW(validate(split));
    std::rotate(split.fields.begin() + 1, split.fields.begin() + 3, split.fields.begin() + 4);
    split.projection_count = 2;
    split.admission        = append_split::eligibility::raw_dv;
    REQUIRE_NOTHROW(validate(split));
    // Two complete RAW descriptors can share a mask read. A retried
    // partial descriptor cannot absorb its neighbour, even for the same p.
    auto owner = std::make_shared<std::vector<append_split>>(3, split);
    physical_inputs inputs;
    for (size_t i = 0; i < 3; ++i) {
      auto& raw       = owner->at(i);
      raw.split_index = i;
      raw.files = {{"/a" + std::to_string(i), 1024, 1, 0}, {"/b" + std::to_string(i), 1024, 1, 0}};
      if (i == 2) raw.partition[0].value = 20;
      inputs.emplace_back(owner, &raw);
    }
    REQUIRE(packed_width(inputs, 0) == 4);
    REQUIRE(packed_width(inputs, 1) == 1);
    REQUIRE(packed_width(inputs, 2) == 2);
    REQUIRE(packed_width(inputs, 4) == 2);
    split.partition.front().value.reset();
    REQUIRE_THROWS_AS(validate(split), std::invalid_argument);
    split.partition.clear();
    REQUIRE_THROWS_AS(validate(split), std::invalid_argument);
  }
  reject("missing kind", [&] { split.projection_count = 2; });
  reject("wrong width", [&] { split.fields[2].signed_byte = false; });
  reject("key shadow", [&] { split.fields.pop_back(); });
  reject("wrong order", [&] { std::swap(split.fields[0], split.fields[1]); });
  reject("DV route", [&] { split.admission = append_split::eligibility::raw_dv; });
}

#ifdef SIRIUS_PAIMON_MOR
TEST_CASE("Paimon MERGE never schedules a prefix or borrows the delivery grant",
          "[scan][paimon_append_host][paimon_mor]")
{
  constexpr uint64_t mib = 1 << 20;
  constexpr int64_t rows = 788000;
  std::vector<file> files{{"/a", 8 * mib, rows, 0}, {"/b", 8 * mib, rows, 0}};
  merge_layout layout{{{"/a", rows, 0, rows - 1}, {"/b", rows, 0, rows - 1}}, {{{{0}, {1}}}}};
  group_limits limits{8, 32 * mib, 64 * mib, 256 * mib, 2 * mib, 64 * mib};
  auto charge          = [&] { return whole_merge_group(files, layout, limits); };
  auto const decode    = next_group(files, 4, limits, false, true);
  auto const copy      = 2 * decoded_column_bytes(decode.rows);
  auto const workspace = deduplicate_workspace(layout, limits.files);
  REQUIRE(charge().device_bytes == decode.decode_bytes() + copy + workspace);
  limits.device_bytes = decode.decode_bytes() + copy + workspace;
  auto q              = charge();
  REQUIRE(q.files == 2);
  REQUIRE(q.rows == 2 * rows);
  REQUIRE(q.decode_bytes() == 16 * mib + 64 * mib + 3 * decoded_column_bytes(rows * 2) +
                                decoded_column_bytes(rows * 2, 1));
  REQUIRE(q.delivery_bytes == 25610240);
  REQUIRE(q.reduction_bytes == workspace);
  SECTION("host grant covers a file-bounded footer and a capped footer")
  {
    files.front().file_size = limits.footer_bytes_per_file / 2;
    limits.host_bytes       = files.front().file_size + files.back().file_size +
                        (files.front().file_size - 12) + limits.footer_bytes_per_file;
    REQUIRE(charge().host_bytes == limits.host_bytes);
    --limits.host_bytes;
    REQUIRE_THROWS_AS(charge(), decode_capacity_error);
    ++limits.host_bytes;
    REQUIRE(charge().files == files.size());
  }
  SECTION("one byte short")
  {
    --limits.device_bytes;
    REQUIRE_THROWS_AS(charge(), decode_capacity_error);
    ++limits.device_bytes;
    REQUIRE(charge().reduction_bytes == workspace);
  }
  SECTION("partition delivery cannot borrow MOR workspace")
  {
    limits.partition_columns = 1;
    limits.device_bytes += copy + 512;
    auto partitioned = charge();
    REQUIRE(partitioned.partition_bytes == copy + 512);
    REQUIRE(partitioned.decode_bytes() == q.decode_bytes());
    REQUIRE(partitioned.reduction_bytes == q.reduction_bytes);
    --limits.device_bytes;
    REQUIRE_THROWS_AS(charge(), decode_capacity_error);
  }
  SECTION("only one compressed input fits")
  {
    limits.compressed_bytes = 8 * mib;
    REQUIRE_THROWS_AS(charge(), decode_capacity_error);
  }
  SECTION("bad descriptors take precedence over capacity")
  {
    limits.host_bytes = 1;
    SECTION("missing physical size")
    {
      layout.decoded_bounds = true;
      for (auto& f : layout.files) {
        f.min_key.reset();
        f.max_key.reset();
      }
    }
    SECTION("ordinal") { layout.groups.front().runs.back().front() = 0; }
    SECTION("file order") { std::swap(files.front(), files.back()); }
    SECTION("schema") { ++files.back().schema_id; }
    SECTION("size") { layout.files.back().file_size = files.back().file_size + 1; }
    SECTION("mapping") { files.back().mapping = {{example().fields[0], example().fields[0]}}; }
    REQUIRE_THROWS_AS(charge(), std::invalid_argument);
  }
  SECTION("delivery exceeds total grant")
  {
    limits.grant_limit = q.device_bytes - 1;
    REQUIRE_THROWS_AS(charge(), decode_capacity_error);
  }
  SECTION("missing run")
  {
    files.pop_back();
    REQUIRE_THROWS_AS(charge(), std::invalid_argument);
  }
  SECTION("different file order")
  {
    std::swap(files.front(), files.back());
    REQUIRE_THROWS_AS(charge(), std::invalid_argument);
  }
  SECTION("additional payload")
  {
    layout.payload.push_back({merge_field::bigint});
    REQUIRE_THROWS_AS(charge(), std::invalid_argument);
  }
  SECTION("different value type")
  {
    layout.payload.front().type = merge_field::date;
    REQUIRE_THROWS_AS(charge(), std::invalid_argument);
  }
  SECTION("multiple groups")
  {
    layout.groups.push_back({{{1}}});
    REQUIRE_THROWS_AS(charge(), std::invalid_argument);
  }
}

#endif
TEST_CASE("Paimon only reports capacity for valid pre-execution grants",
          "[scan][paimon_append][paimon_append_host]")
{
  auto files = example().files;
  group_limits limits{3, 4096, 4096, 1 << 20, 32, 512};
  for (bool dv : {false, true}) {
    auto grant             = [&](group_limits l) { return next_group(files, 2, l, dv); };
    auto constrained       = limits;
    constrained.host_bytes = 1;
    REQUIRE_THROWS_AS(grant(constrained), decode_capacity_error);
    constrained                  = limits;
    constrained.compressed_bytes = 1;
    REQUIRE_THROWS_AS(grant(constrained), decode_capacity_error);
    constrained             = limits;
    constrained.grant_limit = 1;
    REQUIRE_THROWS_AS(grant(constrained), decode_capacity_error);
    constrained              = limits;
    constrained.device_bytes = 1;
    REQUIRE_THROWS_AS(grant(constrained), decode_capacity_error);
    files.front().file_size = 12;
    REQUIRE_THROWS_AS(grant(constrained), std::invalid_argument);
    files.front().file_size = 90;
  }
  auto hard_error = [](auto run) {
    try {
      run();
    } catch (decode_capacity_error const&) {
      return false;
    } catch (std::length_error const&) {
      return true;
    }
    return false;
  };
  CHECK(hard_error([&] { next_group(files, SIZE_MAX, limits); }));
  limits.workspace_bytes = UINT64_MAX;
  CHECK_THROWS_AS(next_group(files, 2, limits), std::overflow_error);
  auto compressed             = limits;
  compressed.compressed_bytes = files.front().file_size - 1;
  CHECK_THROWS_AS(next_group(files, 2, compressed), std::overflow_error);
  CHECK_THROWS_AS(next_group(files, 2, compressed, true), std::overflow_error);
  limits.workspace_bytes -= files.front().file_size;
  limits.device_bytes = UINT64_MAX;
  CHECK_THROWS_AS(next_group(files, 2, limits), std::overflow_error);
  limits.workspace_bytes -= 2 * decoded_column_bytes(files.front().row_count);
  CHECK_THROWS_AS(next_group(files, 2, limits, true), std::overflow_error);
  uint64_t remaining = 0;
  CHECK(hard_error([&] { admit_chunk(1, remaining, false); }));
}

TEST_CASE("Paimon DV reserves aligned window descriptors, mask and both copies",
          "[scan][paimon_append_host][paimon_dv]")
{
  // Two 120-byte windows fit a single 256-byte allocation without the
  // two run descriptors. With them the upload rounds to 512 bytes.
  std::vector<file> files{{"/a", 1024, 960, 0}, {"/b", 1024, 960, 0}};
  group_limits limits{2, 2048, 4096, 1 << 20, 32, 1024};
  auto const decode = next_group(files, 2, limits);
  auto const copy   = 2 * decoded_column_bytes(1920);
  REQUIRE(next_group(files, 2, limits, true).device_bytes ==
          decode.decode_bytes() + 2 * copy + 512 + 2048);
  limits.device_bytes = decode.decode_bytes() + 2 * copy + 512 + 2048;
  auto exact          = next_group(files, 2, limits, true);
  REQUIRE(exact.files == 2);
  REQUIRE(exact.decode_bytes() == decode.decode_bytes());
  auto corrupt         = exact;
  corrupt.device_bytes = exact.delivery_bytes + exact.reduction_bytes;
  REQUIRE_THROWS_AS(corrupt.decode_bytes(), std::length_error);
  REQUIRE(exact.bitmap_bytes == 240);
  REQUIRE(exact.host_bytes == 2048 + 64 + 240);
  REQUIRE(exact.reduction_bytes == copy + 512 + 2048);
  --limits.device_bytes;
  REQUIRE(next_group(files, 2, limits, true).files == 1);
}

TEST_CASE("Paimon rejects an oversized later file before the first grant",
          "[scan][paimon_append][paimon_append_host][paimon_append_schedule]")
{
  auto split = std::make_shared<append_split>(example());
  std::vector<std::shared_ptr<append_split const>> splits{split};
  group_limits limits{1, 110, 142, 1646, 32, 512};
  REQUIRE_NOTHROW(validate_input(splits, limits));
  auto reject = [&](char const* name, auto change) {
    DYNAMIC_SECTION(name)
    {
      change();
      REQUIRE_THROWS_AS(validate_input(splits, limits), decode_capacity_error);
    }
  };
  reject("same split", [&] { split->files.back().file_size = 111; });
  reject("later split", [&] {
    auto tail = std::make_shared<append_split>(*split);
    tail->split_index++;
    tail->files = {{"/p/d", 90, 33, 4}};
    splits.push_back(tail);
  });
}

TEST_CASE("Paimon packs once without spare file or layout capacity",
          "[scan][paimon_append][paimon_append_host][paimon_pack_resident]")
{
  auto const count                = GENERATE(1u, 2u, 9u);
  auto owner                      = std::make_shared<std::vector<append_split>>(count, example());
  std::weak_ptr<void const> alive = owner;
  physical_inputs inputs;
  for (size_t i = 0; i < count; ++i) {
    auto& s       = owner->at(i);
    s.split_index = i;
    s.partition   = {{3, static_cast<int64_t>(i)}};
    auto& f       = s.files.front();
    f.path        = "/" + std::string(96, 'p') + std::to_string(i);
    f.mapping.resize(37, {s.fields.front(), s.fields.front()});
    inputs.emplace_back(owner, &s);
  }
  read_layout layout;
  auto packed = pack_append_reads(inputs, layout);
  REQUIRE(packed.size() == 1);
  auto const& split = *packed.front();
  REQUIRE(split.files.size() == count * 3);
  CHECK(split.files.capacity() == split.files.size());
  CHECK(layout.ends.capacity() == count);
  CHECK(layout.partition_breaks.capacity() == count - 1);
  CHECK((&split == inputs.front().get()) == (count == 1));
  inputs.clear();
  owner.reset();
  REQUIRE_FALSE(alive.expired());
  CHECK(split.files.at((count - 1) * 3).mapping.size() == 37);
  packed.clear();
  REQUIRE(alive.expired());
}

TEST_CASE("Paimon packs independent splits and resumes exactly once at a chunk boundary",
          "[scan][paimon_append][paimon_append_host]")
{
  auto owner = std::make_shared<std::vector<append_split>>(9, example());
  physical_inputs inputs;
  for (size_t i = 0; i < owner->size(); ++i) {
    auto& split       = owner->at(i);
    split.split_index = i;
    split.files       = {{"/p/" + std::to_string(i), 90, 17, 4}};
    inputs.emplace_back(owner, &split);
  }
  group_limits limits{8, 1024, 2048, 1 << 20, 32, 512};
  validate_input(inputs, limits);
  read_layout layout;
  auto reads = pack_append_reads(inputs, layout);
  REQUIRE(reads.size() == 1);
  REQUIRE(reads[0]->files.size() == 9);
  REQUIRE(layout.segment(8) == 8);
  uint64_t remaining = limits.workspace_bytes;
  REQUIRE(admit_chunk(512, remaining, false));
  REQUIRE_FALSE(admit_chunk(1, remaining, true));
  REQUIRE_THROWS_AS(admit_chunk(1, remaining, false), std::length_error);
  auto work = [](size_t n) { return workload{90 * n, 17 * n, 0, n}; };
  // A schema boundary does not predict workspace pressure.
  {
    append_progress progress(work(9));
    progress.claimed({0, 0, 9}, work(9));
    progress.publish({0, 0, 9}, work(8), 128, true);
    CHECK(progress.next(reads)->width() == 8);
  }
  // Pruning and out-of-order completion preserve workspace feedback.
  {
    append_progress progress(work(9));
    progress.claimed({0, 0, 9}, work(4));
    progress.claimed({0, 4, 9}, work(2));
    auto fresh = progress.next(reads).value();
    progress.publish({0, 0, 4}, work(3), 128);
    progress.publish({0, 4, 6}, {}, 0);
    CHECK(progress.forecast(1024, fresh.width()) == 3);
    auto suffix = progress.next(reads).value();
    CHECK(suffix.width() == 1);
    progress.claimed(suffix, work(1));
    CHECK(progress.forecast(256, 8) == 2);
    progress.publish({0, 1, 2}, {}, 128);
    CHECK(progress.forecast(1024, 8) == 8);
  }
  append_progress progress(work(9));
  auto a = progress.next(reads).value();
  REQUIRE(progress.next(reads)->first == a.first);
  progress.claimed(a, work(4));
  auto b = progress.next(reads).value();
  REQUIRE(b.first == 4);
  progress.claimed(b, work(4));
  auto last = progress.next(reads).value();
  REQUIRE(last.first == 8);
  b.end = 8;
  a.end = 4;
  progress.publish(b, work(0), 512);
  progress.publish(a, work(2), 256);
  REQUIRE(progress.remaining().files == 3);
  REQUIRE(progress.remaining().bytes == 270);
  progress.claimed(last, work(1));
  auto tail = progress.next(reads).value();
  REQUIRE(tail.end == 4);
  REQUIRE(tail.first == 2);
  REQUIRE(reads[tail.index]->files[tail.first].path == "/p/2");
  progress.claimed(tail, work(2));
  REQUIRE_FALSE(progress.next(reads));
  progress.publish(last, work(0), 128);
  REQUIRE_FALSE(progress.finished(1));
  REQUIRE_THROWS_AS(progress.publish(tail, work(2), 0), std::logic_error);
  progress.publish(tail, work(0), 256);
  REQUIRE(progress.finished(1));
  REQUIRE(progress.remaining().rows == 0);
  for (auto route : {append_split::eligibility::merge, append_split::eligibility::raw_dv}) {
    owner->front().admission = route;
    read_layout rejected;
    REQUIRE(pack_append_reads(inputs, rejected).empty());
  }
}

TEST_CASE("Independent reads follow resource limits beyond eight files",
          "[scan][paimon_append][paimon_append_host]")
{
  std::vector<file> files(17, file{"/f", 4096, 100, 4});
  group_limits limits{8, 1 << 20, 64 << 20, 64 << 20, 2 << 20, 1 << 20};
  REQUIRE(next_group(files, 2, limits).files == files.size());
  REQUIRE(next_group(files, 2, limits, true).files == files.size());
}

TEST_CASE("Adaptive Paimon claims respect skew, envelope, grant pressure and observed work",
          "[scan][paimon_append][paimon_append_host]")
{
  auto split = example();
  split.files.assign(60, file{"/a", 1024, 100, 4});
  group_limits limits{0, 1 << 20, 64 << 20, 64 << 20, 2 << 20, 1 << 20, 64 << 20, 2, 1, 120};
  group_capacity free{64 << 20, 64 << 20, 1};
  read_layout layout;
  for (size_t i = 2; i <= 60; i += 2)
    layout.ends.push_back(i);
  auto pick = [&](append_progress& progress, size_t first) {
    return choose_group(
      split, std::span{split.files}.subspan(first), first, limits, free, layout, progress);
  };
  auto choose = [&](size_t first = 0) {
    workload total;
    for (auto const& f : std::span{split.files}.subspan(first))
      total.add(f, split.admission == append_split::eligibility::raw_dv);
    append_progress progress(total);
    return pick(progress, first);
  };
  auto before = choose();
  REQUIRE(before.files == 30);
  REQUIRE(before.host_bytes == 30 * (1024 + 1012));
  SECTION("large first unit uses one claim; later small files can still combine")
  {
    split.files[0].row_count = 200000;
    REQUIRE(choose().files == 1);
    REQUIRE(choose(1).files == 29);  // 59 files leave 2950 rows per execution slot.
  }
  SECTION("two local descriptors can coexist, an odd spare cannot open another pair")
  {
    limits.handle_share = 23;
    REQUIRE(choose().files == 11);
    limits.handle_share = 1;
    REQUIRE_THROWS_AS(choose(), std::length_error);
  }
  SECTION("exact short or unavailable balances still try an actual minimum claim")
  {
    free.device_bytes = before.device_bytes - 1;
    REQUIRE(choose().files < before.files);
    free = {};
    REQUIRE(choose().files == 1);
    limits.grant_limit = choose().device_bytes - 1;
    REQUIRE_THROWS_AS(choose(), std::length_error);
  }
  SECTION("DV starts on a whole segment or finishes an isolated remainder")
  {
    split.admission     = append_split::eligibility::raw_dv;
    limits.handle_share = 23;
    REQUIRE(choose().files == 10);
    REQUIRE(choose(1).files == 1);
    REQUIRE(choose(2).files == 10);
    // Roll back a partial second descriptor, but allow the first to
    // degrade to an isolated range when its own second file won't fit.
    REQUIRE(layout.can_cut(0, 1));
    REQUIRE(layout.can_cut(0, 2));
    REQUIRE_FALSE(layout.can_cut(0, 3));
    REQUIRE(layout.can_cut(0, 4));
    REQUIRE(layout.prefix(0, 3) == 2);
    REQUIRE(layout.prefix(1, 3) == 1);
    REQUIRE_THROWS_AS(layout.segment(60), std::out_of_range);
  }
  SECTION("a single free position still balances work across execution slots")
  {
    free.positions = 1;
    REQUIRE(choose(42).files == 9);
    limits.preparation_depth = 8;
    REQUIRE(choose(42).files == 9);
    limits.execution_slots = 3;
    REQUIRE(choose(30).files == 10);
    free.positions = 0;
    REQUIRE(choose(42).files == 1);
  }
  SECTION("preparation lanes do not subdivide an execution share")
  {
    limits.preparation_depth = 4;
    for (auto route :
         {append_split::eligibility::independent_append, append_split::eligibility::raw_dv}) {
      split.admission        = route;
      limits.execution_slots = 2;
      free.window            = 2;
      REQUIRE(choose().files == 30);
      free.window = 4;
      REQUIRE(choose().files == 30);
      limits.execution_slots = 6;
      REQUIRE(choose().files == 10);
    }
  }
  SECTION("the fixed workspace keeps the last wave from splitting into singletons")
  {
    append_progress progress({60 * 1024, 6000, 0, 60});
    size_t first = 0;
    for (size_t width : {30, 15, 15}) {
      auto group = pick(progress, first);
      REQUIRE(group.files == width);
      progress.claimed({0, first, 60}, workload::of(group));
      progress.publish({0, first, first + width}, {}, 128 * width);
      first += width;
    }
    REQUIRE(progress.finished(1));
    REQUIRE(choose(48).files == 12);
    limits.workspace_bytes = 256;
    REQUIRE(choose(48).files == 6);
  }
  SECTION("file shares are limited by projected bytes, not row group count")
  {
    append_progress progress({60 * 1024, 6000, 0, 60});
    progress.claimed({0, 0, 60}, workload::of(before));
    progress.publish({0, 0, 30}, {}, 30 * 128);
    CHECK(progress.forecast(15 * 128, 15) == 15);
    CHECK(progress.forecast(3 * 128, 15) == 3);
  }
  SECTION("completion changes only unclaimed widths")
  {
    append_progress progress({60 * 1024, 6000, 0, 60});
    progress.claimed({0, 0, 60}, workload::of(before));
    free.positions = 2;
    REQUIRE(pick(progress, 30).files == 15);
    progress.publish({0, 0, 30}, {24 * 1024, 2400, 0, 24}, limits.workspace_bytes);
    REQUIRE(progress.remaining().files == 54);
    REQUIRE(pick(progress, 30).files == 5);
    REQUIRE(before.files == 30);
  }
  SECTION("DV packing splits when accumulated O(rows) compaction scratch exceeds decode headroom")
  {
    split.admission = append_split::eligibility::raw_dv;
    for (auto& f : split.files) {
      f.file_size = 1024;
      f.row_count = 4096;  // dv_compaction_scratch_bytes(4096) == 65,536 B per file.
    }
    limits.workspace_bytes = 256 << 10;  // Fits 4 whole files (two 2-file descriptors).
    limits.execution_slots = 1;
    CHECK(choose().files == 4);
    limits.workspace_bytes = 200 << 10;  // Fits 3 files -> rounds down to one 2-file descriptor.
    CHECK(choose().files == 2);
  }
}

TEST_CASE("Paimon contention rechecks a smaller prefix then atomically tries the minimum",
          "[scan][paimon_append][paimon_append_host]")
{
  auto split = example();
  group_limits limits{0, 1 << 20, 64 << 20, 64 << 20, 2 << 20, 1 << 20};
  auto prefix = [&](size_t n) { return next_group(std::span{split.files}.first(n), 2, limits); };
  size_t attempts = 0;
  std::vector<size_t> seen;
  auto charge = prefix(3);
  SECTION("the minimum can still win after the narrower request loses a race")
  {
    auto reserve = [&](group_size g) {
      seen.push_back(g.files);
      return g.files == 1;
    };
    REQUIRE(reserve_prefix(charge, attempts, reserve, prefix));
    REQUIRE(seen == std::vector<size_t>{3, 2, 1});
    REQUIRE(attempts == 3);
    REQUIRE(charge.files == 1);
  }
  SECTION("a release after an empty snapshot needs no further wakeup")
  {
    bool available = false;
    auto reserve   = [&](group_size g) {
      seen.push_back(g.files);
      return available;
    };
    auto recheck = [&](size_t) {
      auto stale = prefix(1);
      available  = true;
      return stale;
    };
    REQUIRE(reserve_prefix(charge, attempts, reserve, recheck));
    REQUIRE(seen == std::vector<size_t>{3, 1});
    REQUIRE(charge.files == 1);
  }
  SECTION("zero balance still registers the final refusal on the minimum")
  {
    auto reserve = [&](group_size g) {
      seen.push_back(g.files);
      return false;
    };
    REQUIRE_FALSE(reserve_prefix(charge, attempts, reserve, [&](size_t) { return prefix(1); }));
    REQUIRE(seen == std::vector<size_t>{3, 1});
    REQUIRE(attempts == 2);
    REQUIRE_FALSE(reserve_prefix(charge, attempts, reserve, prefix));
    REQUIRE(attempts == 1);
    REQUIRE(seen.back() == 1);
  }
}

TEST_CASE("Paimon retries only typed open exhaustion and cuts only at an accepted prefix",
          "[scan][paimon_append][paimon_append_host]")
{
  open_pressure pressure;
  int calls = 0;
  auto fail = [&](std::error_code ec) {
    ++calls;
    throw std::system_error(ec);
  };
  auto busy = [&] { fail({EMFILE, std::generic_category()}); };
  SECTION("the first file gets only one retry")
  {
    REQUIRE_THROWS_AS(open_with_pressure(busy, false, pressure), std::system_error);
    REQUIRE(calls == 2);
    REQUIRE(pressure.retries == 1);
  }
  SECTION("a later cut retains both the retry and process exhaustion")
  {
    auto initial = GENERATE(ENFILE, EMFILE);
    auto first   = [&] {
      if (!calls) fail({initial, std::generic_category()});
      ++calls;
    };
    REQUIRE(open_with_pressure(first, false, pressure));
    REQUIRE(pressure.error == initial);
    auto suffix = [&] { fail({initial == EMFILE ? ENFILE : EMFILE, std::generic_category()}); };
    REQUIRE_FALSE(open_with_pressure(suffix, true, pressure));
    REQUIRE(calls == 3);
    REQUIRE(pressure.retries == 1);
    REQUIRE(pressure.error == EMFILE);
  }
  SECTION("other errors never yield a successful prefix")
  {
    for (auto ec : {std::error_code{EMFILE, std::system_category()},
                    std::make_error_code(std::errc::permission_denied),
                    std::make_error_code(std::errc::operation_canceled)}) {
      REQUIRE_THROWS_AS(open_with_pressure([&] { fail(ec); }, true, pressure), std::system_error);
    }
    REQUIRE_THROWS_AS(
      open_with_pressure([] { throw std::runtime_error("EMFILE"); }, true, pressure),
      std::runtime_error);
    REQUIRE(calls == 3);
    REQUIRE(pressure.error == 0);
  }
}

TEST_CASE("Paimon mapped constants match each original split before packing",
          "[scan][paimon_append][paimon_append_host]")
{
  field day{1, "day", 0, 0, true}, key{0, "key", 0, 0, false};
  auto owner = std::make_shared<std::vector<append_split>>();
  for (auto value : std::vector<std::optional<int64_t>>{42, std::nullopt, 0}) {
    partition_value part{day.id, value};
    file_mapping mapping{{day, part}, {key, key}};
    auto i    = owner->size();
    auto path = "/p/" + std::to_string(i);
    owner->push_back({1,
                      0,
                      i,
                      {day, key},
                      {{path + "/a", 42, 3, 0, mapping}, {path + "/b", 42, 3, 0, mapping}},
                      append_split::eligibility::independent_append,
                      append_split::mapping::field_ids,
                      2,
                      {part}});
  }
  physical_inputs inputs;
  for (auto const& split : *owner)
    inputs.emplace_back(owner, &split);
  REQUIRE_NOTHROW(validate_input(inputs));
  auto reject = [&](size_t index, std::optional<int64_t> wrong) {
    auto& split = owner->at(index);
    auto& part  = std::get<partition_value>(split.files.back().mapping.front().from);
    part.value  = wrong;
    CHECK_THROWS_AS(validate(split), std::invalid_argument);
    CHECK_THROWS_AS(validate_input(inputs), std::invalid_argument);
    part = split.partition.front();
  };
  reject(0, -7);
  reject(1, 0);
  reject(2, std::nullopt);

  // Agreement between files cannot substitute for the original partition.
  auto wrong = *inputs.front();
  for (auto& f : wrong.files)
    std::get<partition_value>(f.mapping.front().from).value = -7;
  CHECK_THROWS_AS(validate(wrong), std::invalid_argument);

  read_layout layout;
  auto packed = pack_append_reads(inputs, layout);
  REQUIRE(packed.size() == 1);
  REQUIRE(layout.partition_breaks == std::vector<size_t>{2, 4});
  REQUIRE_NOTHROW(validate(*packed.front(), layout.partition_breaks));
  auto corrupt = *packed.front();

  std::get<partition_value>(corrupt.files.back().mapping.front().from).value = 42;
  CHECK_THROWS_AS(validate(corrupt, layout.partition_breaks), std::invalid_argument);
}

TEST_CASE("Packed Paimon reads stop at partition changes including null versus zero",
          "[scan][paimon_append][paimon_append_host]")
{
  auto owner = std::make_shared<std::vector<append_split>>(5, example());
  physical_inputs inputs;
  for (size_t i = 0; i < owner->size(); ++i) {
    auto& split            = owner->at(i);
    split.split_index      = i;
    split.files            = {{"/p/" + std::to_string(i), 90, 17, 4}};
    split.projection_count = 2;
    split.fields.push_back({2, "p", 0, 0, false});
    split.fields.push_back({3, "q", 0, 0, true});
    split.partition = {{2, i < 2 ? 10 : 20}, {3, std::nullopt}};
    inputs.emplace_back(owner, &split);
  }
  owner->back().partition.back().value = 0;
  REQUIRE(packed_width(inputs, 0) == 2);
  REQUIRE(packed_width(inputs, 1) == 1);
  REQUIRE(packed_width(inputs, 2) == 2);
  REQUIRE(packed_width(inputs, 4) == 1);
  std::swap(owner->back().partition[0], owner->back().partition[1]);
  REQUIRE_THROWS_AS(validate_input(inputs), std::invalid_argument);
  owner->back().partition = {{2, 10}, {2, 20}};
  REQUIRE_THROWS_AS(validate(*inputs.back()), std::invalid_argument);
}

TEST_CASE("Paimon reserves BIGINT partition broadcasts separately from masks and delivery",
          "[scan][paimon_append][paimon_append_host]")
{
  auto split = example();
  auto files = std::span{split.files}.first(1);
  group_limits limits{0, 1024, 2048, 1 << 20, 32, 512};
  for (bool dv : {false, true}) {
    limits.partition_columns = 0;
    limits.grant_limit       = 0;
    auto base                = next_group(files, 2, limits, dv);
    limits.partition_columns = 2;
    limits.grant_limit       = base.device_bytes + 2 * (2 * decoded_column_bytes(17) + 512);
    auto group               = next_group(files, 2, limits, dv);
    REQUIRE(group.device_bytes == limits.grant_limit);
    REQUIRE(group.decode_bytes() == base.decode_bytes());
    REQUIRE(group.reduction_bytes == base.reduction_bytes);
    --limits.grant_limit;
    REQUIRE_THROWS_AS(next_group(files, 2, limits, dv), std::length_error);
  }
}
