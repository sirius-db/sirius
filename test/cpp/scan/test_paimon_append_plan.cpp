// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "op/scan/paimon/paimon_append_plan.hpp"
#include "utils/scoped_temp_directory.hpp"

#include <dlfcn.h>
#include <paimon/fs/file_system_factory.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stop_token>
#include <utility>

namespace {
using namespace sirius::op::scan;
namespace fs = std::filesystem;
struct planner {
  fs::path root = fs::path(SIRIUS_PAIMON_TEST_DATA) / "append_basic";
  paimon_read_metadata metadata{root.string(), "main", {}, 0, 2, {}};
  std::weak_ptr<void> retained;
  paimon_planning_environment env{std::make_shared<int>(1),
                                  {},
                                  {16, 16, 16384, 4096, 4096, 1024, 8 << 20},
                                  [this](uint64_t bytes) -> std::shared_ptr<void> {
                                    REQUIRE(bytes == env.limits.max_pool_bytes);
                                    if (!retained.expired()) return {};
                                    auto grant = std::make_shared<int>(1);
                                    retained   = grant;
                                    return grant;
                                  }};
  planner()
  {
    static const bool loaded = [] {
      for (auto lib :
           {SIRIUS_PAIMON_LOCAL_MODULE, SIRIUS_PAIMON_AVRO_MODULE, SIRIUS_PAIMON_PARQUET_MODULE}) {
        if (!dlopen(lib, RTLD_NOW | RTLD_LOCAL)) throw std::runtime_error(dlerror());
      }
      return true;
    }();
    (void)loaded;
    std::ifstream file(root / "schema/schema-0");
    REQUIRE(file.good());
    std::ostringstream json;
    json << file.rdbuf();
    metadata.schema_json = json.str();
    auto local           = paimon::FileSystemFactory::Get("local", metadata.path, {});
    REQUIRE(local.ok());
    env.filesystem = std::move(local).value();
  }
  auto run(std::vector<int32_t> ids = {1, 0}) { return plan_paimon_append(metadata, ids, env, {}); }
};

TEST_CASE("Paimon plans bound and historical append snapshots without authorizing direct reads",
          "[paimon_append_plan]")
{
  planner p;
  for (int snapshot : {2, 1}) {
    p.metadata.snapshot_id = snapshot;
    auto plan              = p.run();
    REQUIRE(plan->snapshot_id == snapshot);
    REQUIRE(plan->schema_id == 0);
    REQUIRE(plan->admission == paimon_append_plan::decision::missing_split_eligibility);
    REQUIRE(plan->fields.size() == 2);
    REQUIRE(plan->fields[0].name == "amount");
    REQUIRE(plan->fields[0].nullable);
    REQUIRE(plan->fields[1].id == 0);
    REQUIRE_FALSE(plan->fields[1].nullable);
    REQUIRE(plan->splits.size() == 1);
    auto const& files = plan->splits[0].files;
    REQUIRE(files.size() == size_t(snapshot));
    for (auto const& f : files) {
      INFO(f.path);
      REQUIRE(fs::file_size(f.path) == uint64_t(f.file_size));
      REQUIRE(f.schema_id == 0);
      auto const first =
        f.path ==
        (p.root / "bucket-0/data-d4e61164-1465-4a7e-9d93-a24709c43615-0.parquet").string();
      if (!first)
        REQUIRE(f.path ==
                (p.root / "bucket-0/data-0e37a213-7502-41ca-a735-1ce737074985-0.parquet").string());
      REQUIRE(f.row_count == (first ? 3 : 1));
      if (snapshot == 1) REQUIRE(first);
    }
  }
}
template <class F>
void refuses(paimon_refusal expected, F call)
{
  try {
    call();
    FAIL("expected the planner to refuse");
  } catch (paimon_planning_error const& error) {
    INFO(error.what());
    REQUIRE(error.reason == expected);
  }
}

TEST_CASE("Paimon preserves an empty binding and never replaces an expired snapshot",
          "[paimon_append_plan]")
{
  planner p;
  p.metadata.snapshot_id.reset();
  auto empty = plan_paimon_append(p.metadata, {0, 1}, {{}, {}, p.env.limits, {}}, {});
  REQUIRE_FALSE(empty->snapshot_id);
  REQUIRE(empty->splits.empty());
  REQUIRE(empty->fields.at(0).name == "id");
  REQUIRE(empty->admission == paimon_append_plan::decision::empty);
  p.metadata.snapshot_id = 42;
  try {
    p.run();
    FAIL("missing snapshot accepted");
  } catch (paimon_planning_error const&) {
    FAIL("missing snapshot became a routing decision");
  } catch (std::runtime_error const& e) {
    REQUIRE(std::string(e.what()).find("snapshot") != std::string::npos);
  }
  REQUIRE(p.retained.expired());
  p.metadata.snapshot_id = 1;
  REQUIRE(p.run()->snapshot_id == 1);
}

TEST_CASE("Paimon rejects incompatible bindings and field maps before reading data",
          "[paimon_append_plan]")
{
  planner p;
  auto const valid = p.metadata;
  for (auto const& [key, value] :
       std::map<std::string, std::string>{{"merge-engine", "deduplicate"},
                                          {"deletion-vectors.enabled", "true"},
                                          {"data-evolution.enabled", "true"},
                                          {"file.format", "orc"},
                                          {"manifest.format", "parquet"},
                                          {"scan.snapshot-id", "1"},
                                          {"scan.fallback-branch", "other"}}) {
    p.metadata.options = {{key, value}};
    refuses(paimon_refusal::unsupported, [&] { p.run(); });
  }
  p.metadata = valid;
  for (auto ids : std::vector<std::vector<int32_t>>{{}, {1, 1}, {0, -1}, {2}})
    refuses(paimon_refusal::unsupported, [&] { p.run(ids); });
  p.metadata.schema_json.replace(p.metadata.schema_json.find("amount"), 6, "renamed");
  REQUIRE_THROWS_WITH(p.run(), Catch::Matchers::ContainsSubstring("schema mismatch"));
  p.metadata           = valid;
  p.metadata.schema_id = 1;
  refuses(paimon_refusal::unsupported, [&] { p.run(); });
  REQUIRE(p.retained.expired());
}

TEST_CASE("Paimon enforces cumulative manifest limits before decoding admitted bytes",
          "[paimon_append_plan]")
{
  planner p;
  // Snapshot 2 has two 897-byte manifest lists and two 2210-byte manifests.
  p.env.limits = {2, 2, 6214, 2210, 176, 459, 8 << 20};
  REQUIRE(p.run()->splits.size() == 1);
  auto& l = p.env.limits;
  for (auto limit : {&l.max_manifest_list_rows,
                     &l.max_manifest_entry_rows,
                     &l.max_manifest_bytes,
                     &l.max_manifest_file_bytes,
                     &l.max_block_decompressed_bytes,
                     &l.max_snapshot_bytes}) {
    --*limit;
    refuses(paimon_refusal::limit, [&] { p.run(); });
    REQUIRE(p.retained.expired());
    ++*limit;
  }
  l.max_pool_bytes = 4096;
  refuses(paimon_refusal::limit, [&] { p.run(); });
  REQUIRE(p.retained.expired());
  l.max_pool_bytes = 8 << 20;
  REQUIRE(p.run()->snapshot_id == 2);
}

TEST_CASE("Paimon retains the reservation through the last consumer and releases on stop",
          "[paimon_append_plan]")
{
  planner p;
  auto result  = p.run();
  auto delayed = result;
  result.reset();
  REQUIRE_FALSE(p.retained.expired());
  refuses(paimon_refusal::pressure, [&] { p.run(); });
  REQUIRE(delayed->splits.at(0).files.size() == 2);
  delayed.reset();
  REQUIRE(p.retained.expired());
  bool available = GENERATE(true, false);
  CAPTURE(available);
  std::stop_source stop;
  auto reserve       = p.env.reserve_pool;
  p.env.reserve_pool = [&](uint64_t bytes) {
    auto claim = available ? reserve(bytes) : std::shared_ptr<void>{};
    stop.request_stop();
    return claim;
  };
  for (int i = 0; i < 2; ++i) {
    try {
      plan_paimon_append(
        p.metadata, {0}, p.env, sirius::scan_manager::preparation_stop_token(stop.get_token()));
      FAIL("stop ignored");
    } catch (std::system_error const& e) {
      REQUIRE(e.code() == std::errc::operation_canceled);
    }
    REQUIRE(p.retained.expired());
  }
  p.env.reserve_pool = reserve;
  REQUIRE(p.run()->snapshot_id == 2);
}
}  // namespace

TEST_CASE("Paimon preserves corrupt input failures through later refusals and reopens",
          "[paimon_append_plan]")
{
  sirius::test::scoped_temp_directory temp;
  planner p;
  auto copy = fs::path(temp.directory) / "test.db" / "append_basic";
  fs::create_directories(copy);
  fs::copy(p.root, copy, fs::copy_options::recursive);
  p.metadata.path   = copy.string();
  auto hard_failure = [&]() -> std::string {
    try {
      p.run();
    } catch (paimon_planning_error const& e) {
      FAIL("routing refusal replaced I/O failure: " << e.what());
    } catch (std::runtime_error const& e) {
      REQUIRE(p.retained.expired());
      return e.what();
    }
    FAIL("invalid plan accepted");
  };
  SECTION("evolved table")
  {
    fs::copy_file(copy / "schema/schema-0", copy / "schema/schema-1");
    refuses(paimon_refusal::unsupported, [&] { p.run(); });
    REQUIRE(p.retained.expired());
  }
  SECTION("truncated snapshot")
  {
    std::ofstream(copy / "snapshot/snapshot-2") << "{";
    auto failure = hard_failure();
    REQUIRE_FALSE(failure.empty());
  }
  SECTION("repeated stored keys cannot mask missing field types or options")
  {
    using replacement = std::pair<std::string, std::string>;
    auto [from, to]   = GENERATE(replacement{R"("type": "BIGINT NOT NULL")", R"("id": 0)"},
                               replacement{R"("bucket": "-1")", R"("file.format": "parquet")"});
    CAPTURE(from);
    auto stored = p.metadata.schema_json;
    auto pos    = stored.find(from);
    REQUIRE(pos != std::string::npos);
    stored.replace(pos, from.size(), to);
    std::ofstream(copy / "schema/schema-0") << stored;
    auto failure = hard_failure();
    CHECK_THAT(failure, Catch::Matchers::ContainsSubstring("Duplicate Paimon key"));
  }
  SECTION("truncated stored schema")
  {
    std::ofstream(copy / "schema/schema-0") << "{";
    auto failure = hard_failure();
    REQUIRE_FALSE(failure.empty());
  }
  SECTION("first list cannot decode and the second exceeds the byte limit")
  {
    auto file = copy / "manifest/manifest-list-5a10e6e2-e185-4a19-81c4-a73cd717c9e9-0";
    std::ifstream in(file, std::ios::binary);
    std::string data{std::istreambuf_iterator<char>(in), {}};
    auto pos = data.find("ManifestFileMeta");
    REQUIRE(pos != std::string::npos);
    data[pos] = '!';  // Invalid Avro name. Container framing and counts remain intact.
    std::ofstream(file, std::ios::binary) << data;
    auto first                      = hard_failure();
    p.env.limits.max_manifest_bytes = data.size();
    auto second                     = hard_failure();
    REQUIRE(second == first);
  }
  p.metadata.path                 = p.root.string();
  p.env.limits.max_manifest_bytes = 16384;
  REQUIRE(p.run()->snapshot_id == 2);
}
