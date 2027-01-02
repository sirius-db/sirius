// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "op/scan/paimon/paimon_append_plan.hpp"
#include "op/scan/paimon/paimon_query_budget.hpp"
#include "scan/paimon_plan_test_helpers.hpp"
#include "scan_manager/preparation_fixture.hpp"
#include "sirius/exception.hpp"
#include "utils/scoped_temp_directory.hpp"

#include <paimon/fs/file_system.h>
#include <paimon/memory/memory_pool.h>
#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
#include "op/scan/paimon/sdk_read_plan.hpp"

#include <paimon/api.h>
#include <paimon/catalog/catalog.h>
#include <paimon/predicate/predicate_builder.h>
#include <paimon/table/source/data_split.h>
#endif

#include <array>
#include <barrier>
#include <chrono>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <semaphore>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace sirius::op::scan;
using namespace sirius::op::scan::paimon_plan_test;
namespace fs = std::filesystem;

enum class stop_at {
  none,
  start,
  schema_probe,
  snapshot_probe,
  manifest_open,
  seek,
  position,
  short_read,
  read,
  sdk_cancelled,
  failed_read
};
struct planning_observation {
  std::stop_source stop;
  std::function<void()> after_read;
  stop_at point      = stop_at::none;
  bool io_after_stop = false;
  bool hint_opened   = false;
  size_t data_manifests{};
  std::vector<std::string> snapshot_probes;
  bool retired_with_modules = false;
};

struct observed_manifest final : paimon::InputStream {
  std::unique_ptr<paimon::InputStream> source;
  planning_observation& obs;

  observed_manifest(std::unique_ptr<paimon::InputStream> input, planning_observation& state)
    : source(std::move(input)), obs(state)
  {
  }
  paimon::Status Seek(int64_t offset, paimon::SeekOrigin origin) override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    auto status = source->Seek(offset, origin);
    if (status.ok() && obs.point == stop_at::seek) obs.stop.request_stop();
    return status;
  }
  paimon::Result<int64_t> GetPos() const override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    auto pos = source->GetPos();
    if (pos.ok() && obs.point == stop_at::position) obs.stop.request_stop();
    return pos;
  }
  paimon::Result<int64_t> Read(char* dst, int64_t size) override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    auto read = source->Read(dst, obs.point == stop_at::short_read ? 1 : size);
    if (read.ok() && obs.after_read) obs.after_read();
    if (read.ok() && (obs.point == stop_at::read || obs.point == stop_at::short_read ||
                      obs.point == stop_at::failed_read)) {
      obs.stop.request_stop();
      if (obs.point == stop_at::failed_read) return paimon::Status::IOError("manifest read failed");
    }
    return read;
  }
  paimon::Status Close() override { return source->Close(); }
  paimon::Result<int64_t> Length() const override { return source->Length(); }
  paimon::Result<std::string> GetUri() const override { return source->GetUri(); }
  paimon::Result<int64_t> Read(char* dst, int64_t size, int64_t offset) override
  {
    return source->Read(dst, size, offset);
  }
  void ReadAsync(char* dst,
                 int64_t size,
                 int64_t offset,
                 std::function<void(paimon::Status)>&& callback) override
  {
    source->ReadAsync(dst, size, offset, std::move(callback));
  }
};

struct observed_filesystem final : paimon::FileSystem {
  using Status = paimon::Status;
  std::shared_ptr<paimon::FileSystem> local;
  std::weak_ptr<void> modules;
  planning_observation& obs;

  observed_filesystem(paimon_planning_environment const& env, planning_observation& state)
    : local(env.filesystem), modules(env.modules), obs(state)
  {
  }
  ~observed_filesystem() override
  {
    local.reset();
    obs.retired_with_modules = !modules.expired();
  }
  paimon::Result<bool> Exists(std::string const& name) const override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    auto result = local->Exists(name);
    if (obs.point == stop_at::schema_probe && name.ends_with("/schema/schema-1"))
      obs.stop.request_stop();
    return result;
  }
  paimon::Result<paimon::FileStatus> GetFileStatus(std::string const& name) const override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    auto result = local->GetFileStatus(name);
    if (fs::path(name).parent_path().filename() == "snapshot") {
      obs.snapshot_probes.push_back(name);
      if (obs.point == stop_at::snapshot_probe) obs.stop.request_stop();
    }
    return result;
  }
  paimon::Result<std::unique_ptr<paimon::InputStream>> Open(std::string const& name) const override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    obs.hint_opened |= name.ends_with("/snapshot/EARLIEST") || name.ends_with("/snapshot/LATEST");
    auto input = local->Open(name);
    if (!input.ok() || fs::path(name).parent_path().filename() != "manifest") return input;
    auto const base = fs::path(name).filename().string();
    if (base.starts_with("manifest-") && !base.starts_with("manifest-list-")) ++obs.data_manifests;
    if (obs.point == stop_at::sdk_cancelled) return Status::Cancelled("independent SDK failure");
    if (obs.point == stop_at::manifest_open) obs.stop.request_stop();
    return std::unique_ptr<paimon::InputStream>(
      std::make_unique<observed_manifest>(std::move(input).value(), obs));
  }
  Status ListDir(std::string const&, std::vector<paimon::BasicFileStatus>*) const override
  {
    return Status::NotImplemented("list");
  }
  Status ListFileStatus(std::string const&, std::vector<paimon::FileStatus>*) const override
  {
    return Status::NotImplemented("list");
  }
  paimon::Result<std::unique_ptr<paimon::OutputStream>> Create(std::string const&,
                                                               bool) const override
  {
    return Status::NotImplemented("write");
  }
  Status Mkdirs(std::string const&) const override { return Status::NotImplemented("write"); }
  Status Rename(std::string const&, std::string const&) const override
  {
    return Status::NotImplemented("write");
  }
  Status Delete(std::string const&, bool) const override { return Status::NotImplemented("write"); }
};

TEST_CASE("Paimon retires the filesystem before modules on every planning exit",
          "[paimon_append_plan]")
{
  planning_observation obs;
  planner p;
  auto modules     = std::weak_ptr<void>(p.env.modules);
  p.env.filesystem = std::make_shared<observed_filesystem>(p.env, obs);
  auto run         = [&] {
    sirius::scan_manager::preparation_stop_token token(obs.stop.get_token());
    return plan_paimon_append(p.metadata, {0}, std::move(p.env), token);
  };
  SECTION("empty")
  {
    p.metadata.snapshot_id.reset();
    REQUIRE(run()->admission == paimon_append_plan::decision::empty);
  }
  SECTION("Both snapshot boundaries use the bound listing without opening global hints")
  {
    auto const snapshot    = GENERATE(1, 2);
    p.metadata.snapshot_id = snapshot;
    auto plan              = run();
    REQUIRE(plan->snapshot_id == snapshot);
    REQUIRE(plan->splits.at(0).files.size() == static_cast<size_t>(snapshot));
    auto const bound = (p.root / "snapshot" / ("snapshot-" + std::to_string(snapshot))).string();
    CHECK(obs.snapshot_probes == std::vector<std::string>(2, bound));
    CHECK_FALSE(obs.hint_opened);
  }
  SECTION("expired")
  {
    p.metadata.snapshot_id = 42;
    REQUIRE_THROWS_WITH(run(), Catch::Matchers::ContainsSubstring("snapshot"));
  }
  SECTION("stop between storage calls")
  {
    obs.point = GENERATE(stop_at::start,
                         stop_at::schema_probe,
                         stop_at::snapshot_probe,
                         stop_at::manifest_open,
                         stop_at::seek,
                         stop_at::position,
                         stop_at::short_read,
                         stop_at::read);
    CAPTURE(static_cast<int>(obs.point));
    if (obs.point == stop_at::start) obs.stop.request_stop();
    if (obs.point == stop_at::position) p.env.limits.max_manifest_file_bytes = 0;
    REQUIRE_THROWS_AS(run(), sirius::query_interrupted);
    REQUIRE(obs.stop.stop_requested());
    CHECK_FALSE(obs.io_after_stop);
    planner reopened;
    REQUIRE(reopened.run()->snapshot_id == 2);
  }
  SECTION("stop during final pool shrink prevents plan publication")
  {
    bool const fail = GENERATE(false, true);
    CAPTURE(fail);
    p.env.shrink_pool = [&](uint64_t) {
      obs.stop.request_stop();
      if (fail) throw std::runtime_error("pool shrink failed");
    };
    if (fail) {
      REQUIRE_THROWS_WITH(run(), Catch::Matchers::ContainsSubstring("pool shrink failed"));
    } else {
      REQUIRE_THROWS_AS(run(), sirius::query_interrupted);
    }
    CHECK(obs.stop.stop_requested());
    CHECK(p.retained.expired());
    planner reopened;
    REQUIRE(reopened.run()->snapshot_id == 2);
  }
  SECTION("SDK cancellation without a statement stop remains a read failure")
  {
    obs.point = stop_at::sdk_cancelled;
    REQUIRE_THROWS_WITH(run(), Catch::Matchers::ContainsSubstring("independent SDK failure"));
    CHECK_FALSE(obs.stop.stop_requested());
  }
  SECTION("a failed read keeps its error even when it also requests stop")
  {
    obs.point = stop_at::failed_read;
    REQUIRE_THROWS_WITH(run(), Catch::Matchers::ContainsSubstring("manifest read failed"));
    CHECK(obs.stop.stop_requested());
    CHECK_FALSE(obs.io_after_stop);
  }
  SECTION("delayed consumer")
  {
    auto plan = run();
    REQUIRE_FALSE(modules.expired());
    REQUIRE_FALSE(obs.retired_with_modules);
    REQUIRE(plan->splits.at(0).files.size() == 2);
  }
  CHECK(obs.retired_with_modules);
  CHECK(modules.expired());
  CHECK(p.retained.expired());
}

TEST_CASE("Paimon preserves corrupt input failures through later refusals and reopens",
          "[paimon_append_plan]")
{
  sirius::test::scoped_temp_directory temp;
  planning_observation obs;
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
  auto declined = [&] {
    auto result = p.run();
    REQUIRE(result->admission == paimon_split_decision::missing_split_eligibility);
    CHECK(result->snapshot_id == p.metadata.snapshot_id);
    CHECK(result->fields.size() == 2);
    CHECK_FALSE(result->partition_pruned_empty);
    CHECK(result->raw_splits.empty());
    CHECK(result->splits.empty());
    CHECK_FALSE(result->owner);
    CHECK(p.retained.expired());
  };
  SECTION("evolved table")
  {
    fs::copy_file(copy / "schema/schema-0", copy / "schema/schema-1");
    declined();
    fs::rename(copy / "snapshot/snapshot-2", copy / "snapshot/expired");
    CHECK_THAT(hard_failure(), Catch::Matchers::ContainsSubstring("snapshot"));
  }
  SECTION("Only well-formed unsupported side inputs decline")
  {
    auto key      = GENERATE("indexManifest", "changelogManifestList");
    auto snapshot = copy / "snapshot/snapshot-2";
    std::ifstream input(snapshot);
    std::string original{std::istreambuf_iterator<char>(input), {}};
    REQUIRE(original.starts_with("{"));
    auto set = [&](std::string value) {
      std::ofstream(snapshot) << "{\"" << key << "\":" << value << "," << original.substr(1);
    };
    set("17");
    CHECK_FALSE(hard_failure().empty());
    set(std::string_view(key) == "indexManifest" ? "\"index-manifest-\"" : "\"manifest-\"");
    CHECK_FALSE(hard_failure().empty());
    set(std::string_view(key) == "indexManifest" ? "\"index-manifest-a\"" : "\"manifest-list-b\"");
    declined();
  }
  SECTION("truncated snapshot")
  {
    std::ofstream(copy / "snapshot/snapshot-2") << "{";
    REQUIRE_FALSE(hard_failure().empty());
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
    CHECK_THAT(hard_failure(), Catch::Matchers::ContainsSubstring("Duplicate Paimon key"));
  }
  SECTION("truncated stored schema")
  {
    std::ofstream(copy / "schema/schema-0") << "{";
    REQUIRE_FALSE(hard_failure().empty());
    std::ofstream(copy / "schema/schema-0", std::ios::binary)
      << p.metadata.schema_json << std::string((1 << 20) + 1, ' ');
    refuses(paimon_refusal::limit, [&] { p.run(); });
    CHECK(p.retained.expired());
  }
  auto const list = copy / "manifest/manifest-list-5a10e6e2-e185-4a19-81c4-a73cd717c9e9-0";
  SECTION("A complete multi-frame Zstd block declines but a truncated tail fails")
  {
    using namespace std::string_literals;
    auto header =
      "Obj\x01\x04\x14"
      "avro.codec\x12zstandard\x16"
      "avro.schema\x0e\"bytes\"\x00"s;
    auto sync  = std::string(16, 's');
    auto data  = "\x28\xb5\x2f\xfd\x20\x01\x09\x00\x00\x00"s;
    auto skip  = "\x50\x2a\x4d\x18\x00\x00\x00\x00"s;
    auto write = [&](std::string block, char count = 2) {
      std::ofstream(list, std::ios::binary)
        << header << sync << count << static_cast<char>(block.size() * 2) << block << sync;
    };
    write(skip + data);
    auto const limit                    = p.env.limits.max_manifest_list_rows;
    p.env.limits.max_manifest_list_rows = 0;
    refuses(paimon_refusal::limit, [&] { p.run(); });
    p.env.limits.max_manifest_list_rows = limit;
    declined();
    write(skip + data, 0);
    CHECK_THAT(hard_failure(), Catch::Matchers::ContainsSubstring("empty data block"));
    auto streaming_empty                     = "\x28\xb5\x2f\xfd\x00\x48\x01\x00\x00"s;
    auto const capacity                      = p.env.limits.max_block_decompressed_bytes;
    constexpr uint64_t streaming_block_bound = 128 * 1024;
    write(streaming_empty, 0);
    p.env.limits.max_block_decompressed_bytes = streaming_block_bound - 1;
    refuses(paimon_refusal::limit, [&] { p.run(); });
    p.env.limits.max_block_decompressed_bytes = streaming_block_bound;
    declined();
    write(streaming_empty.substr(0, streaming_empty.size() - 1), 0);
    CHECK_THAT(hard_failure(), Catch::Matchers::ContainsSubstring("Zstd frame"));
    write(data + streaming_empty, 0);
    CHECK_THAT(hard_failure(), Catch::Matchers::ContainsSubstring("empty data block"));
    p.env.limits.max_block_decompressed_bytes = capacity;
    write(data + data);
    p.env.limits.max_block_decompressed_bytes = 1;
    refuses(paimon_refusal::limit, [&] { p.run(); });
    p.env.limits.max_block_decompressed_bytes = capacity;
    declined();
    write(data + data.substr(0, data.size() - 1));
    CHECK_THAT(hard_failure(), Catch::Matchers::ContainsSubstring("Zstd frame"));
    header.replace(header.find("\x12zstandard"),
                   10,
                   "\x0e"
                   "deflate"s);
    write("\x63\x00\x00"s);
    declined();
  }
  SECTION("a broken Avro sync marker is a read failure")
  {
    std::fstream file(list, std::ios::binary | std::ios::in | std::ios::out);
    file.seekg(-1, std::ios::end);
    auto last = file.get();
    REQUIRE(last != EOF);
    file.seekp(-1, std::ios::end);
    file.put(static_cast<char>(last ^ 1));
    file.close();
    REQUIRE(file.good());
    CHECK_THAT(hard_failure(), Catch::Matchers::ContainsSubstring("Avro sync marker"));
  }
  SECTION("a manifest that grows after the read cannot be decoded")
  {
    obs.after_read = [&] {
      std::ofstream out(list, std::ios::binary | std::ios::app);
      out.put('!');
      out.close();
      REQUIRE(out.good());
    };
    auto local       = p.env.filesystem;
    p.env.filesystem = std::make_shared<observed_filesystem>(p.env, obs);
    auto error       = hard_failure();
    p.env.filesystem = std::move(local);
    CHECK_THAT(error, Catch::Matchers::ContainsSubstring("metadata size changed"));
  }
  SECTION("Java streaming Zstd frames are charged at their output bound")
  {
    planner streaming(sirius::test::test_project_root() /
                      "test/cpp/integration/data/paimon_planning/plain.db/zstd");
    streaming.metadata.snapshot_id = 1;
    for (auto const* name : {"manifest-90e38533-b716-436c-a912-6c090810bdf2-0",
                             "manifest-list-6530671f-a00d-435b-bf5a-a80d5e612066-1"}) {
      CAPTURE(name);
      std::ifstream in(streaming.root / "manifest" / name, std::ios::binary);
      REQUIRE(in.good());
      std::string data{std::istreambuf_iterator<char>(in), {}};
      REQUIRE(data.find("\x28\xb5\x2f\xfd\x00", 0, 5) != std::string::npos);
    }
    // A refused plan must not retire an earlier scan still held by a consumer.
    auto peer       = p.run();
    auto observe    = peer->pool_observer();
    auto const live = observe();
    REQUIRE(live.peak_bytes > 0);
    constexpr uint64_t bound                          = 128 * 1024;
    streaming.env.limits.max_block_decompressed_bytes = bound - 1;
    refuses(paimon_refusal::limit, [&] { streaming.run({0}); }, "max_block_decompressed_bytes");
    REQUIRE(streaming.retained.expired());
    REQUIRE_FALSE(p.retained.expired());
    CHECK(observe().current_bytes == live.current_bytes);
    streaming.env.limits.max_block_decompressed_bytes = bound;
    {
      auto plan = streaming.run({0});
      REQUIRE_FALSE(streaming.retained.expired());
      REQUIRE(plan->snapshot_id == 1);
      REQUIRE(plan->splits.size() == 1);
      REQUIRE(plan->splits.front().files.size() == 1);
      auto const& file = plan->splits.front().files.front();
      CHECK(file.row_count == 1);
      CHECK(file.file_size == 330);
      CHECK(fs::file_size(file.path) == uint64_t(file.file_size));
    }
    CHECK(streaming.retained.expired());
    CHECK_FALSE(p.retained.expired());
    peer.reset();
    CHECK(p.retained.expired());
    CHECK(observe().current_bytes == 0);
  }
  SECTION("a renamed list still consumes the list allowance")
  {
    auto snapshot = copy / "snapshot/snapshot-2";
    std::ifstream input(snapshot);
    std::string data{std::istreambuf_iterator<char>(input), {}};
    auto name = list.filename().string();
    auto pos  = data.find(name);
    REQUIRE(pos != std::string::npos);
    data.replace(pos, name.size(), "manifest-renamed");
    std::ofstream(snapshot) << data;
    fs::rename(list, list.parent_path() / "manifest-renamed");
    REQUIRE(p.run()->snapshot_id == 2);
    p.env.limits.max_manifest_list_rows = 1;
    refuses(paimon_refusal::limit, [&] { p.run(); });
    CHECK(p.retained.expired());
    p.env.limits.max_manifest_list_rows = 2;
  }
  SECTION("first list cannot decode and the second exceeds the byte limit")
  {
    std::ifstream in(list, std::ios::binary);
    std::string data{std::istreambuf_iterator<char>(in), {}};
    auto pos = data.find("ManifestFileMeta");
    REQUIRE(pos != std::string::npos);
    data[pos] = '!';
    std::ofstream(list, std::ios::binary) << data;
    auto first                      = hard_failure();
    p.env.limits.max_manifest_bytes = data.size();
    REQUIRE(hard_failure() == first);
  }
#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
  uint64_t resident    = 0;
  auto record_resident = [&](uint64_t bytes) { resident = bytes; };
  SECTION("An unprojected long field is charged during binding and released on failure")
  {
    p.env.shrink_pool = record_resident;
    REQUIRE(p.run({1})->snapshot_id == 2);
    REQUIRE(resident > sizeof(std::string));
    REQUIRE(p.retained.expired());
    auto const original = p.metadata.schema_json;
    auto const limit    = p.env.limits.max_pool_bytes;
    auto pos            = original.find(R"("name": "id")");
    REQUIRE(pos != std::string::npos);
    // The unchanged output fits, but even the writer name alone fills the grant.
    p.metadata.schema_json.replace(pos + std::string_view(R"("name": ")").size(), 2, resident, 'x');
    std::ofstream(copy / "schema/schema-0") << p.metadata.schema_json;
    p.env.limits.max_pool_bytes = resident;
    auto reserve =
      std::exchange(p.env.reserve_pool, [](uint64_t) { return std::shared_ptr<void>{}; });
    refuses(paimon_refusal::limit, [&] { p.run({1}); }, "plan metadata exceeds grant");
    p.env.reserve_pool = std::move(reserve);
    CHECK(p.retained.expired());
    p.env.limits.max_pool_bytes = limit;
    p.metadata.schema_json      = original;
    std::ofstream(copy / "schema/schema-0") << original;
    REQUIRE(p.run({1})->snapshot_id == 2);
    CHECK(p.retained.expired());
  }
  SECTION("Relocating the table charges only the live path copies")
  {
    p.env.shrink_pool = record_resident;
    auto fixed        = [&] {
      auto plan = p.run();
      REQUIRE(plan->raw_splits.size() == 1);
      auto const& files = plan->raw_splits.front()->files;
      REQUIRE(files.size() == 2);
      auto paths = std::string(p.metadata.path).capacity() + 1;
      for (auto const& file : files)
        paths += file.path.capacity() + 1;
      for (auto const& file : plan->descriptor(0)->Files())
        paths += file.FileMeta().file_path.capacity() + 1;
      REQUIRE(resident >= paths + plan->pool_usage().current_bytes);
      return resident - paths - plan->pool_usage().current_bytes;
    };
    auto const base = fixed();
    REQUIRE(p.retained.expired());
    auto longer = copy.parent_path() / ("append_basic_" + std::string(sizeof(std::string), 'x'));
    fs::rename(copy, longer);
    p.metadata.path = longer.string();
    CHECK(fixed() == base);
    CHECK(p.retained.expired());
  }
  SECTION("A repeated MOR bucket across multiple splits declines without failing")
  {
    auto const warehouse                             = fs::path(temp.directory) / "mor_warehouse";
    std::map<std::string, std::string> const fs_opts = {{"file-system", "local"}};
    auto catalog = paimon::Catalog::Create(warehouse.string(), fs_opts);
    REQUIRE(catalog.ok());
    REQUIRE(catalog.value()->CreateDatabase("mor", fs_opts, true).ok());

    struct schema_holder {
      ArrowSchema fields[2]{};
      ArrowSchema* ptrs[2]{&fields[0], &fields[1]};
    };
    auto* holder = new schema_holder{};
    for (int i = 0; i < 2; ++i)
      holder->fields[i] = {"l",
                           i == 0 ? "k" : "v",
                           nullptr,
                           i == 0 ? int64_t{0} : int64_t{ARROW_FLAG_NULLABLE},
                           0,
                           nullptr,
                           nullptr,
                           +[](ArrowSchema* s) { s->release = nullptr; }};
    ArrowSchema c_schema{"+s",
                         "",
                         nullptr,
                         0,
                         2,
                         holder->ptrs,
                         nullptr,
                         +[](ArrowSchema* s) {
                           for (int64_t i = 0; i < s->n_children; ++i)
                             if (s->children[i]->release) s->children[i]->release(s->children[i]);
                           delete static_cast<schema_holder*>(s->private_data);
                           s->release = nullptr;
                         },
                         holder};
    auto created = catalog.value()->CreateTable(paimon::Identifier("mor", "multi_split"),
                                                &c_schema,
                                                {},
                                                {"k"},
                                                {{"bucket", "1"},
                                                 {"file.format", "parquet"},
                                                 {"manifest.format", "avro"},
                                                 {"manifest.compression", "null"},
                                                 {"merge-engine", "deduplicate"},
                                                 {"write-only", "true"}},
                                                false);
    if (c_schema.release) c_schema.release(&c_schema);
    REQUIRE(created.ok());

    auto const table_path = warehouse / "mor.db" / "multi_split";
    auto built_write      = paimon::WriteContextBuilder(table_path.string(), "sirius-test-mor")
                         .SetOptions(fs_opts)
                         .WithStreamingMode(true)
                         .Finish();
    REQUIRE(built_write.ok());
    auto writer = paimon::FileStoreWrite::Create(std::move(built_write).value());
    REQUIRE(writer.ok());

    struct row_holder {
      alignas(64) uint8_t valid[64]{1};
      alignas(64) int64_t k[8]{};
      alignas(64) int64_t v[8]{};
      void const* struct_bufs[1]{nullptr};
      void const* k_bufs[2]{nullptr, k};
      void const* v_bufs[2]{valid, v};
      ArrowArray cols[2]{};
      ArrowArray* ptrs[2]{&cols[0], &cols[1]};
    };
    auto release_array = +[](ArrowArray* a) {
      for (int64_t c = 0; c < a->n_children; ++c)
        if (a->children[c] && a->children[c]->release) a->children[c]->release(a->children[c]);
      delete static_cast<std::shared_ptr<row_holder>*>(a->private_data);
      a->private_data = nullptr;
      a->release      = nullptr;
    };
    std::vector<std::shared_ptr<paimon::CommitMessage>> all_messages;
    std::string file_for_key_7;
    for (int64_t i = 0; i < 34; ++i) {
      auto row  = std::make_shared<row_holder>();
      row->k[0] = i;
      row->v[0] = i * 10;
      for (int c = 0; c < 2; ++c)
        row->cols[c] = {1,
                        0,
                        0,
                        2,
                        0,
                        c == 0 ? row->k_bufs : row->v_bufs,
                        nullptr,
                        nullptr,
                        release_array,
                        new std::shared_ptr<row_holder>(row)};
      ArrowArray batch_array{1,
                             0,
                             0,
                             1,
                             2,
                             row->struct_bufs,
                             row->ptrs,
                             nullptr,
                             release_array,
                             new std::shared_ptr<row_holder>(row)};
      paimon::RecordBatchBuilder rb(&batch_array);
      rb.SetBucket(0);
      rb.SetRowKinds({paimon::RecordBatch::RowKind::INSERT});
      auto built_batch = rb.Finish();
      if (!built_batch.ok()) {
        if (batch_array.release) batch_array.release(&batch_array);
        FAIL(built_batch.status().ToString());
      }
      auto wrote = writer.value()->Write(std::move(built_batch).value());
      if (batch_array.release) batch_array.release(&batch_array);
      REQUIRE(wrote.ok());
      auto msgs = writer.value()->PrepareCommit(false, i);
      REQUIRE(msgs.ok());
      REQUIRE(msgs.value().size() == 1);
      if (i == 7) {
        REQUIRE(msgs.value().front() != nullptr);
        auto files = msgs.value().front()->GetAddedDataFiles((table_path / "bucket-0").string());
        REQUIRE(files.ok());
        REQUIRE(files.value().size() == 1);
        file_for_key_7 = files.value().front().file_path;
      }
      all_messages.push_back(std::move(msgs.value().front()));
    }
    auto built_commit = paimon::CommitContextBuilder(table_path.string(), "sirius-test-mor")
                          .SetOptions(fs_opts)
                          .Finish();
    REQUIRE(built_commit.ok());
    auto committer = paimon::FileStoreCommit::Create(std::move(built_commit).value());
    REQUIRE(committer.ok());
    REQUIRE(committer.value()->Commit(all_messages).ok());
    REQUIRE(writer.value()->Close().ok());

    auto built_scan = paimon::ScanContextBuilder(table_path.string())
                        .SetOptions({{"file-system", "local"},
                                     {"scan.mode", "from-snapshot-full"},
                                     {"scan.snapshot-id", "1"}})
                        .Finish();
    REQUIRE(built_scan.ok());
    auto scanner = paimon::TableScan::Create(std::move(built_scan).value());
    REQUIRE(scanner.ok());
    auto sdk_plan = scanner.value()->CreatePlan();
    REQUIRE(sdk_plan.ok());
    REQUIRE(sdk_plan.value()->Splits().size() >= 2);
    for (auto const& s : sdk_plan.value()->Splits()) {
      auto const* ds = dynamic_cast<paimon::DataSplit const*>(s.get());
      REQUIRE(ds != nullptr);
      CHECK(ds->Bucket() == 0);
    }

    planner mor_plan(table_path);
    mor_plan.metadata.snapshot_id = 1;
    mor_plan.env.limits           = {256, 256, 4 << 20, 1 << 20, 1 << 20, 1 << 20, 32 << 20};
    REQUIRE(classify_paimon_read(mor_plan.metadata, {0, 1}) == paimon_split_decision::merge);
    auto result = mor_plan.run({0, 1});
    REQUIRE(result->admission == paimon_split_decision::missing_split_eligibility);
    CHECK(result->snapshot_id == 1);
    CHECK_FALSE(result->partition_pruned_empty);
    CHECK(result->raw_splits.empty());
    CHECK(result->splits.empty());
    CHECK_FALSE(result->owner);
    CHECK(mor_plan.retained.expired());

    using fn                 = paimon_parquet::filter_node;
    using lit                = paimon_parquet::filter_literal;
    mor_plan.metadata.filter = fn{fn::op::equal, 0, {{lit::kind::bigint, 7}}, {}};
    auto single_mor          = mor_plan.run({0, 1});
    REQUIRE(single_mor->admission == paimon_split_decision::merge);
    CHECK_FALSE(single_mor->partition_pruned_empty);
    REQUIRE(single_mor->raw_splits.size() == 1);
    REQUIRE(single_mor->raw_splits.front()->files.size() == 1);
    CHECK(single_mor->raw_splits.front()->files.front().path == file_for_key_7);
    single_mor.reset();
    REQUIRE(mor_plan.retained.expired());

    mor_plan.metadata.filter = fn{fn::op::equal, 0, {{lit::kind::bigint, 999}}, {}};
    auto empty_mor           = mor_plan.run({0, 1});
    CHECK(empty_mor->admission == paimon_split_decision::empty);
    CHECK(empty_mor->partition_pruned_empty);
    CHECK(empty_mor->splits.empty());
    CHECK(empty_mor->raw_splits.empty());
    empty_mor.reset();
    REQUIRE(mor_plan.retained.expired());
  }
#endif
  p.env.shrink_pool               = {};
  p.metadata.path                 = p.root.string();
  p.env.limits.max_manifest_bytes = 16384;
  REQUIRE(p.run()->snapshot_id == 2);
}

#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
TEST_CASE("Paimon keeps both explicit and predicate-derived partition pruning",
          "[paimon_append_plan][paimon_descriptor]")
{
  using namespace paimon_parquet;
  sirius::test::scoped_temp_directory temp;
  auto root = fs::path(temp.directory) / "test.db" / "partition_range";
  fs::create_directories(root / "schema");
  std::ofstream(root / "schema/schema-0") << R"({
    "version":3,"id":0,"highestFieldId":2,"fields":[
      {"id":0,"name":"k","type":"BIGINT NOT NULL"},
      {"id":1,"name":"p","type":"BIGINT NOT NULL"},
      {"id":2,"name":"q","type":"BIGINT NOT NULL"}],
    "partitionKeys":["p","q"],"primaryKeys":[],"timeMillis":1,
    "options":{"bucket":"1","bucket-key":"k","write-only":"true","file.format":"parquet",
               "manifest.format":"avro","manifest.compression":"null"}})";
  planning_observation obs;
  planner p(root);
  p.metadata.snapshot_id = 1;
  {
    // The stack owns the single row until the writer and batch have retired.
    alignas(64) int64_t values[3][8]{{7}, {10}, {2}};
    void const* buffers[3][2]{};
    ArrowArray columns[3]{};
    ArrowArray* children[3]{};
    auto release = +[](ArrowArray* a) {
      for (int64_t i = 0; i < a->n_children; ++i)
        if (auto child = a->children[i]; child->release) child->release(child);
      a->release = nullptr;
    };
    for (int i = 0; i < 3; ++i) {
      buffers[i][1] = values[i];
      columns[i]    = {1, 0, 0, 2, 0, buffers[i], nullptr, nullptr, release, nullptr};
      children[i]   = &columns[i];
    }
    void const* top[]{nullptr};
    ArrowArray rows{1, 0, 0, 1, 3, top, children, nullptr, release, nullptr};
    std::map<std::string, std::string> const opts{{"file-system", "local"}};
    auto write = paimon::WriteContextBuilder(root.string(), "partition-test")
                   .SetOptions(opts)
                   .WithStreamingMode(true)
                   .Finish();
    REQUIRE(write.ok());
    auto writer = paimon::FileStoreWrite::Create(std::move(write).value());
    REQUIRE(writer.ok());
    paimon::RecordBatchBuilder batch(&rows);
    batch.SetBucket(0);
    batch.SetPartition({{"p", "10"}, {"q", "2"}});
    batch.SetRowKinds({paimon::RecordBatch::RowKind::INSERT});
    auto built = batch.Finish();
    REQUIRE(built.ok());
    REQUIRE(writer.value()->Write(std::move(built).value()).ok());
    auto files = writer.value()->PrepareCommit(false, 1);
    REQUIRE(files.ok());
    auto commit =
      paimon::CommitContextBuilder(root.string(), "partition-test").SetOptions(opts).Finish();
    REQUIRE(commit.ok());
    auto sink = paimon::FileStoreCommit::Create(std::move(commit).value());
    REQUIRE(sink.ok());
    REQUIRE(sink.value()->Commit(files.value()).ok());
    REQUIRE(writer.value()->Close().ok());
    if (rows.release) rows.release(&rows);
  }
  p.env.filesystem            = std::make_shared<observed_filesystem>(p.env, obs);
  p.metadata.partition_equals = {{1, 10}};
  using op                    = filter_node::op;
  using kind                  = filter_literal::kind;
  auto run                    = [&](bool hit) {
    obs.data_manifests = 0;
    auto result        = p.run({0, 1, 2});
    REQUIRE(result->snapshot_id == 1);
    CHECK(result->partition_pruned_empty == !hit);
    CHECK(result->raw_splits.size() == size_t(hit));
    CHECK((obs.data_manifests != 0) == hit);
  };
  run(true);
  auto const match  = filter_node{op::equal, 1, {{kind::bigint, 10}}};
  auto const miss   = filter_node{op::greater_than, 2, {{kind::bigint, 5}}};
  p.metadata.filter = filter_node{op::and_op, -1, {}, {match, miss}};
  run(false);
  p.metadata.filter = filter_node{op::greater_than, 2, {{kind::bigint, 1}}};
  run(true);
  p.metadata.partition_equals = {{1, 20}};
  run(false);
  p.metadata.filter = match;
  run(false);
}

TEST_CASE("Two simultaneous Paimon plans settle separate slots of one budget",
          "[paimon_append_plan][paimon_descriptor]")
{
  namespace sm = sirius::scan_manager;
  planning_observation obs[2];
  planner scans[2];
  auto const pool = scans[0].env.limits.max_pool_bytes;
  auto const host = 2 * pool;
  sm::test::test_reservation_provider provider;
  provider.grant_bytes = host;
  std::shared_ptr<paimon_parquet::append_split const> last;
  {
    sm::preparation_ledger ledger(provider);
    std::array envelope{sm::scan_envelope{{}, {host}, true}};
    REQUIRE(ledger.admit(envelope, sm::memory_space_id(cucascade::memory::Tier::HOST, 0)).deferred);
    paimon_query_budget query(host, {8, 8, 8, 8, 8}, {{pool, host, 1}, {pool, host, 1}});
    query.prepare(ledger);
    std::array<std::shared_ptr<paimon_append_plan const>, 2> plans;
    std::array<std::exception_ptr, 2> errors{};
    std::array<uint64_t, 2> retained{};
    std::array<bool, 2> reached{};
    std::binary_semaphore reading[]{std::binary_semaphore(0), std::binary_semaphore(0)};
    auto run = [&](size_t i) {
      try {
        auto env          = scans[i].env;
        env.filesystem    = std::make_shared<observed_filesystem>(env, obs[i]);
        bool first        = true;
        obs[i].after_read = [&] {
          if (!std::exchange(first, false)) return;
          // Match the preparation fixture's hold timeout. A regression
          // serializing both scans must fail instead of blocking the suite.
          reading[i].release();
          reached[i] = reading[1 - i].try_acquire_for(std::chrono::seconds(5));
        };
        env.reserve_pool = [&](uint64_t n) { return query.reserve_pool(i, n); };
        env.shrink_pool  = [&](uint64_t n) {
          retained[i] = n;
          query.shrink_pool(i, n);
        };
        plans[i] = plan_paimon_append(scans[i].metadata, {1, 0}, std::move(env), {});
        query.register_plan(i, {1, 1, host, 1});
      } catch (...) {
        errors[i] = std::current_exception();
      }
      obs[i].after_read = {};
    };
    std::jthread worker(run, 0);
    run(1);
    worker.join();
    for (auto const& error : errors)
      if (error) std::rethrow_exception(error);
    query.require_ready();
    auto gate = std::make_shared<sm::preparation_gate>();
    query.bind_wakeup(sm::preparation_wakeup{gate});
    for (size_t i : {0u, 1u}) {
      REQUIRE(reached[i]);
      REQUIRE(obs[i].data_manifests > 0);
      REQUIRE(plans[i]->raw_splits.size() == 1);
      REQUIRE(retained[i] >= plans[i]->pool_usage().current_bytes);
      auto first = query.reserve_group(i, 1, 1);
      REQUIRE(first);
      paimon_query_budget::notify_started(first);
      CHECK(query.available(i).host_bytes == host - retained[0] - retained[1] - 2);
    }
    last = plans[1]->raw_splits.front();
  }
  REQUIRE(provider.outstanding() == 1);
  last.reset();
  CHECK(provider.outstanding() == 0);
}

TEST_CASE("Paimon charges live file mappings once across two scans",
          "[paimon_append_plan][paimon_descriptor]")
{
  namespace sm = sirius::scan_manager;
  using namespace paimon_parquet;
  enum class balance { short_host, exact, one_spare };
  auto const room    = GENERATE(balance::short_host, balance::exact, balance::one_spare);
  bool const reverse = GENERATE(false, true);
  CAPTURE(reverse, static_cast<int>(room));
  planner p;
  auto const pool = p.env.limits.max_pool_bytes;
  auto const host = 2 * pool;
  sm::test::test_reservation_provider provider;
  provider.grant_bytes = host;
  std::shared_ptr<append_split const> delayed;
  {
    sm::preparation_ledger ledger(provider);
    std::array envelope{sm::scan_envelope{{}, {host}, true}};
    REQUIRE(ledger.admit(envelope, sm::memory_space_id(cucascade::memory::Tier::HOST, 0)).deferred);
    paimon_query_budget query(host, {8, 8, 8, 8, 8}, {{pool, host, 1}, {pool, host, 1}});
    query.prepare(ledger);
    std::array<std::shared_ptr<paimon_append_plan const>, 2> plans;
    std::array<uint64_t, 2> retained{}, extra{};
    for (size_t step = 0; step < plans.size(); ++step) {
      auto const slot    = reverse ? 1 - step : step;
      auto ids           = slot ? std::vector<int32_t>{1, 0} : std::vector<int32_t>{0};
      p.metadata.options = {{"source.split.target-size", "1"},
                            {"source.split.open-file-cost", "1"}};
      p.env.reserve_pool = [&](uint64_t bytes) { return query.reserve_pool(slot, bytes); };
      p.env.shrink_pool  = [&](uint64_t bytes) {
        retained[slot] = bytes;
        query.shrink_pool(slot, bytes);
      };
      auto const& plan = plans[slot] = p.run(ids);
      REQUIRE(plan->raw_splits.size() == 2);
      REQUIRE(plan->splits.size() == 2);
      auto const sdk = plan->pool_usage().current_bytes;
      REQUIRE(retained[slot] >= sdk);
      extra[slot] = retained[slot] - sdk;
      // Independent lower bound. Even the elements alone outlive the SDK scan.
      uint64_t minimum = 0;
      for (auto const& s : plan->raw_splits) {
        REQUIRE(s->files.size() == 1);
        auto const& f = s->files.front();
        REQUIRE(f.mapping.size() == ids.size());
        REQUIRE(f.path.size() > sizeof(std::string));
        minimum += sizeof(file) + f.path.size() + 1 + s->fields.size() * sizeof(field) +
                   f.mapping.size() * sizeof(mapped_field);
        CHECK(plan->splits.at(s->split_index).files.data() == s->files.data());
      }
      INFO("fields=" << ids.size() << " sdk=" << sdk << " extra=" << extra[slot]
                     << " minimum=" << minimum);
      CHECK(extra[slot] >= minimum);
    }
    // Each projection adds one plan field and one SDK + Sirius mapping
    // per file. Names and types are inline in this schema.
    uint64_t delta = sizeof(paimon_plan_field);
    for (auto const& split : plans[1]->raw_splits) {
      auto i             = split->split_index;
      auto const& wide   = plans[1]->descriptor(i)->Files().front().FieldMapping();
      auto const& narrow = plans[0]->descriptor(i)->Files().front().FieldMapping();
      REQUIRE(wide.capacity() >= narrow.capacity());
      delta += sizeof(mapped_field) +
               (wide.capacity() - narrow.capacity()) * sizeof(paimon::FieldReadInfo);
    }
    CHECK(extra[1] == extra[0] + delta);
    // A keyed projection may remove a partition constant. A packed copy
    // allocates only the remaining elements, even if the source has spare room.
    auto sample       = plans[1]->raw_splits.front()->files.front();
    auto const before = file_copy_heap_bytes(sample);
    sample.mapping.reserve(sample.mapping.size() + 1);
    auto const copy = sample;
    REQUIRE(copy.mapping.capacity() < sample.mapping.capacity());
    CHECK(file_copy_heap_bytes(sample) == before);
    CHECK(file_copy_heap_bytes(sample) == file_copy_heap_bytes(copy));
    auto const available = host - retained[0] - retained[1];
    REQUIRE(available > 2);
    auto const first = reverse ? 1u : 0u;
    query.register_plan(first, {1, 1, 1, 1});
    if (room == balance::short_host) {
      REQUIRE_THROWS_AS(query.register_plan(1 - first, {available, 1, available, 1}),
                        paimon_query_floor_error);
      REQUIRE_THROWS_AS(query.require_ready(), std::system_error);
    } else {
      auto const floor = available - 1 - (room == balance::one_spare);
      query.register_plan(1 - first, {floor, 1, floor, 1});
      query.require_ready();
      delayed = plans[1]->raw_splits.back();
      if (room == balance::one_spare) {
        // Both plans and both execution floors stay live. Only HOST is scarce.
        auto gate = std::make_shared<sm::preparation_gate>();
        query.bind_wakeup(sm::preparation_wakeup{gate});
        auto left  = query.reserve_group(first, 1, 1);
        auto right = query.reserve_group(1 - first, floor, 1);
        REQUIRE(left);
        REQUIRE(right);
        paimon_query_budget::notify_started(left);
        paimon_query_budget::notify_started(right);
        for (size_t i : {0u, 1u}) {
          REQUIRE(query.available(i).host_bytes == 1);
          REQUIRE(query.available(i).device_bytes == 1);
        }
        std::array<std::shared_ptr<void const>, 2> next;
        std::barrier start(2);
        auto claim = [&](size_t i) {
          start.arrive_and_wait();
          next[i] = query.reserve_group(i, 1, 1);
        };
        {
          std::jthread worker(claim, 0);
          claim(1);
        }
        REQUIRE(bool(next[0]) != bool(next[1]));
        auto const waiting = next[0] ? 1u : 0u;
        auto last          = next[1 - waiting];
        next[1 - waiting].reset();
        CHECK(gate->wake_generation == 0);
        CHECK(query.available(waiting).host_bytes == 0);
        last.reset();
        CHECK(gate->wake_generation == 1);
        auto retry = query.reserve_group(waiting, 1, 1);
        REQUIRE(retry);
        CHECK_FALSE(query.reserve_group(1 - waiting, 1, 1));
        query.cancel();
        CHECK(gate->wake_generation == 2);
        for (size_t i : {0u, 1u}) {
          REQUIRE_THROWS_AS(query.reserve_group(i, 1, 1), std::system_error);
        }
        retry.reset();
        left.reset();
        right.reset();
        CHECK(gate->wake_generation == 2);
      }
    }
  }
  CHECK(provider.outstanding() == (room == balance::short_host ? 0 : 1));
  if (delayed) {
    CHECK(delayed->files.front().mapping.size() == 2);
    delayed.reset();
    CHECK(provider.outstanding() == 0);
  }
}

TEST_CASE("Paimon charges retained file predicates to disjoint statement pool grants",
          "[paimon_append_plan][paimon_descriptor]")
{
  namespace sm = sirius::scan_manager;
  using namespace paimon_parquet;
  bool const multi_scan = GENERATE(false, true);
  bool const packed     = GENERATE(false, true);
  bool const short_host = GENERATE(false, true);
  CAPTURE(multi_scan, packed, short_host);
  planner p;
  if (packed)
    p.metadata.options = {{"source.split.target-size", "1"}, {"source.split.open-file-cost", "1"}};
  // Same projected files without the optional heap predicate.
  uint64_t plain    = 0;
  p.env.shrink_pool = [&](uint64_t bytes) { plain = bytes; };
  auto sdk          = p.run()->pool_usage().current_bytes;
  REQUIRE(plain > sdk);
  // An IN list crosses the inline boundary and matches both input files.
  using kind        = filter_literal::kind;
  p.metadata.filter = filter_node{
    filter_node::op::in_list, 0, {{kind::bigint, 1}, {kind::bigint, 2}, {kind::bigint, 3}}, {}};
  auto const scans = multi_scan ? 2u : 1u;
  auto const pool  = p.env.limits.max_pool_bytes;
  auto const host  = pool * scans;
  sm::test::test_reservation_provider provider;
  provider.grant_bytes = host;
  std::shared_ptr<append_split const> delayed;
  {
    sm::preparation_ledger ledger(provider);
    std::array envelope{sm::scan_envelope{{}, {host}, true}};
    REQUIRE(ledger.admit(envelope, sm::memory_space_id(cucascade::memory::Tier::HOST, 0)).deferred);
    paimon_query_budget query(host,
                              {8, 8, 8, UINT64_MAX, 8},
                              std::vector<paimon_query_budget::scan_limit>(scans, {pool, host, 1}));
    query.prepare(ledger);
    std::vector<std::shared_ptr<paimon_append_plan const>> plans;
    auto remaining = host;
    for (size_t i = 0; i < scans; ++i) {
      uint64_t charge    = 0;
      p.env.reserve_pool = [&](uint64_t bytes) { return query.reserve_pool(i, bytes); };
      p.env.shrink_pool  = [&](uint64_t bytes) {
        charge = bytes;
        query.shrink_pool(i, bytes);
      };
      auto plan = p.run({1, 0});
      REQUIRE(plan->raw_splits.size() == (packed ? 2 : 1));
      uint64_t expected = plain - sdk + plan->pool_usage().current_bytes;
      size_t files      = 0;
      for (auto const& split : plan->raw_splits) {
        for (auto const& file : split->files) {
          ++files;
          REQUIRE(file.pushdown_filter == p.metadata.filter);
          expected += file.pushdown_filter->literals.capacity() * sizeof(filter_literal);
        }
      }
      REQUIRE(files == 2);
      REQUIRE(charge == expected);
      REQUIRE(charge <= pool);
      remaining -= charge;
      plans.push_back(std::move(plan));
    }
    // Consume every byte except the retained plan charges. One extra byte cannot fit.
    REQUIRE(remaining >= scans);
    auto settle = [&] {
      for (size_t i = 0; i < scans; ++i) {
        auto const floor = i == 0 ? remaining - (scans - 1) + short_host : uint64_t{1};
        query.register_plan(i, {floor, 1, floor, 1});
      }
    };
    if (short_host) {
      REQUIRE_THROWS_AS(settle(), paimon_query_floor_error);
    } else {
      settle();
      query.require_ready();
      CHECK(query.available(0).host_bytes == remaining - (scans - 1));
    }
    delayed = plans.front()->raw_splits.front();
  }
  REQUIRE(provider.outstanding() == 1);
  CHECK(delayed->files.front().pushdown_filter == p.metadata.filter);
  delayed.reset();
  CHECK(provider.outstanding() == 0);
}

TEST_CASE("Paimon keeps inline file predicates without borrowing deletion vector capacity",
          "[paimon_append_plan][paimon_descriptor]")
{
  using namespace paimon_parquet;
  using physical_read::retain_file_filter;
  using builder = paimon::PredicateBuilder;
  using type    = paimon::FieldType;
  using kind    = filter_literal::kind;
  static_assert(sizeof(filter_node::literals) <= sizeof(std::vector<filter_literal>));
  uint64_t room = 0;
  field id{7, "id", 0, 0, false};
  auto resolve = [&](int32_t index) { return index == 0 ? &id : nullptr; };
  auto equal   = builder::Equal(0, "id", type::BIGINT, paimon::Literal(int64_t{-1}));
  auto hint    = retain_file_filter(equal.get(), resolve, room, [] {});
  REQUIRE(hint);
  CHECK(hint->field_id == id.id);
  REQUIRE(hint->literals.size() == 1);
  CHECK(hint->literals.front() == filter_literal{kind::bigint, -1});
  auto packed = *hint;
  CHECK(packed == *hint);
  CHECK(packed.literals.data() != hint->literals.data());
  auto inside = [](filter_node const& n) {
    auto offset = reinterpret_cast<uintptr_t>(n.literals.data()) - reinterpret_cast<uintptr_t>(&n);
    return offset <= sizeof(n) - sizeof(filter_literal);
  };
  CHECK(inside(*hint));
  CHECK(inside(packed));
  auto null_check = builder::IsNull(0, "id", type::BIGINT);
  auto empty      = retain_file_filter(null_check.get(), resolve, room, [] {});
  REQUIRE(empty);
  CHECK(empty->operation == filter_node::op::is_null);
  CHECK(empty->literals.empty());
  auto wrong_name = builder::Equal(0, "other", type::BIGINT, paimon::Literal(int64_t{1}));
  CHECK_FALSE(retain_file_filter(wrong_name.get(), resolve, room, [] {}));
  auto missing = builder::Equal(1, "id", type::BIGINT, paimon::Literal(int64_t{1}));
  CHECK_FALSE(retain_file_filter(missing.get(), resolve, room, [] {}));
  id           = field{9, "amount", 12, 2, true};
  auto decimal = builder::GreaterOrEqual(
    0, "amount", type::DECIMAL, paimon::Literal(paimon::Decimal::FromUnscaledLong(-700, 12, 2)));
  auto amount = retain_file_filter(decimal.get(), resolve, room, [] {});
  REQUIRE(amount);
  REQUIRE(amount->literals.size() == 1);
  CHECK(amount->operation == filter_node::op::greater_or_equal);
  CHECK(amount->literals.front() == filter_literal{kind::decimal12, -700});
  CHECK(inside(*amount));
  id.precision = 15;
  CHECK_FALSE(retain_file_filter(decimal.get(), resolve, room, [] {}));
  CHECK(room == 0);
}

TEST_CASE("Paimon discards over-budget file predicates atomically and checks cancellation",
          "[paimon_append_plan][paimon_descriptor]")
{
  using namespace paimon_parquet;
  using namespace physical_read;
  using builder = paimon::PredicateBuilder;
  auto leaf     = builder::Equal(0, "id", paimon::FieldType::BIGINT, paimon::Literal(int64_t{1}));
  auto tree     = leaf;
  // Alternate operators so a flattened AND cannot stand in for a deep tree.
  for (int depth = 0; depth < 8; ++depth) {
    auto next = depth % 2 ? builder::Or({tree, leaf}) : builder::And({tree, leaf});
    REQUIRE(next.ok());
    tree = std::move(next).value();
  }
  auto wide = builder::Or(std::vector<std::shared_ptr<paimon::Predicate>>(64, tree));
  REQUIRE(wide.ok());
  field const id{7, "id", 0, 0, false};
  auto resolve = [&](int32_t index) { return index == 0 ? &id : nullptr; };
  auto deep    = tree;
  for (size_t i = 8; i <= filter_node::max_depth; ++i) {
    auto next = i % 2 ? builder::Or({deep, leaf}) : builder::And({deep, leaf});
    REQUIRE(next.ok());
    deep = std::move(next).value();
    if (i + 1 >= filter_node::max_depth) {
      uint64_t spare = UINT64_MAX;
      auto retained  = retain_file_filter(deep.get(), resolve, spare, [] {});
      CHECK(bool(retained) == (i + 1 == filter_node::max_depth));
      if (!retained) CHECK(spare == UINT64_MAX);
    }
  }
  auto list = builder::In(
    0, "id", paimon::FieldType::BIGINT, {paimon::Literal(int64_t{1}), paimon::Literal(int64_t{2})});
  auto const one = 2 * sizeof(filter_literal);
  uint64_t room  = 2 * one;
  auto first     = retain_file_filter(list.get(), resolve, room, [] {});
  REQUIRE(first);
  CHECK(first->field_id == id.id);
  REQUIRE(first->literals.size() == 2);
  CHECK(room == one);
  CHECK_FALSE(retain_file_filter(wide.value().get(), resolve, room, [] {}));
  CHECK(room == one);
  CHECK(retain_file_filter(list.get(), resolve, room, [] {}));
  CHECK(room == 0);
  CHECK_FALSE(retain_file_filter(list.get(), resolve, room, [] {}));
  room = one - 1;
  CHECK_FALSE(retain_file_filter(list.get(), resolve, room, [] {}));
  CHECK(room == one - 1);
  ++room;
  auto pair = retain_file_filter(list.get(), resolve, room, [] {});
  REQUIRE(pair);
  auto packed = *pair;
  CHECK(packed == *pair);
  CHECK(packed.literals.data() != pair->literals.data());
  CHECK(room == 0);
  room = UINT64_MAX;
  REQUIRE(retain_file_filter(wide.value().get(), resolve, room, [] {}));
  auto const total = UINT64_MAX - room;
  REQUIRE(total > 64 * one);
  room = total - 1;
  CHECK_FALSE(retain_file_filter(wide.value().get(), resolve, room, [] {}));
  CHECK(room == total - 1);
  room       = total;
  int visits = 0;
  auto stop  = [&] {
    if (++visits == 4) throw std::system_error(std::make_error_code(std::errc::operation_canceled));
  };
  REQUIRE_THROWS_AS(retain_file_filter(wide.value().get(), resolve, room, stop), std::system_error);
  CHECK(room == total);
  REQUIRE(retain_file_filter(wide.value().get(), resolve, room, [] {}));
  CHECK(room == 0);
  std::vector<filter_node> nodes;
  room = UINT64_MAX;
  CHECK_FALSE(reserve_filter_storage(nodes, SIZE_MAX, room));
  CHECK(nodes.capacity() == 0);
  CHECK(room == UINT64_MAX);
}

TEST_CASE("Paimon validates every decimal pruning literal before SDK conversion",
          "[paimon_append_plan][paimon_descriptor]")
{
  using namespace paimon_parquet;
  planner p;
  auto const large = GENERATE(false, true);
  auto const kind  = large ? filter_literal::kind::decimal15 : filter_literal::kind::decimal12;
  auto const bound = large ? 1'000'000'000'000'000LL : 1'000'000'000'000LL;
  if (large) {
    auto& schema = p.metadata.schema_json;
    schema.replace(schema.find("DECIMAL(12"), 10, "DECIMAL(15");
  }
  auto& f = p.metadata.filter;
  f       = filter_node{filter_node::op::in_list, 1, {{kind, bound - 1}, {kind, 1 - bound}}};
  CHECK(classify_paimon_read(p.metadata, {1}) == paimon_split_decision::raw);
  for (auto bad : std::array<int64_t, 4>{bound, -bound, INT64_MIN, INT64_MAX}) {
    CAPTURE(large, bad);
    f->literals.back().unscaled = bad;
    refuses(paimon_refusal::unsupported, [&] { p.run({1}); }, "decimal out of range");
    CHECK(p.retained.expired());
  }
}

TEST_CASE("Paimon SDK predicate pushdown validates filters and binds per-file descriptors",
          "[paimon_append_plan][paimon_descriptor]")
{
  using fn  = paimon_parquet::filter_node;
  using lit = paimon_parquet::filter_literal;
  planner p;
  p.env.modules = load_paimon_append_modules();

  SECTION("an oversized optional predicate is omitted as a whole")
  {
    // Make every leaf exclude every file. Dropping the hint must preserve
    // the full snapshot for residual evaluation, without retaining a prefix.
    fn tree{fn::op::greater_than, 0, {{lit::kind::bigint, INT64_MAX}}};
    size_t nodes = 1;
    while (nodes * sizeof(fn) <= p.env.limits.max_pool_bytes) {
      auto const width =
        std::min<size_t>(64, 1 + p.env.limits.max_pool_bytes / (nodes * sizeof(fn)));
      tree  = fn{fn::op::and_op, -1, {}, std::vector<fn>(width, tree)};
      nodes = 1 + width * nodes;
    }
    p.metadata.filter = std::move(tree);
    auto plan         = p.run({0, 1});
    REQUIRE(plan->raw_splits.size() == 1);
    auto const& files = plan->raw_splits.front()->files;
    REQUIRE(files.size() == 2);
    for (auto const& file : files)
      CHECK_FALSE(file.pushdown_filter);
    CHECK_FALSE(plan->partition_pruned_empty);
  }
  SECTION("valid and invalid leaf predicates")
  {
    auto bad_filter   = p.metadata;
    bad_filter.filter = fn{fn::op::equal, 99, {{lit::kind::bigint, 1}}, {}};
    refuses(paimon_refusal::unsupported, [&] { classify_paimon_read(bad_filter, {0, 1}); });
    bad_filter.filter = fn{fn::op::equal, 0, {{lit::kind::decimal12, 100}}, {}};
    refuses(paimon_refusal::unsupported, [&] { classify_paimon_read(bad_filter, {0, 1}); });

    p.metadata.filter = fn{fn::op::greater_or_equal, 1, {{lit::kind::decimal12, 700}}, {}};
    auto pushed_plan  = p.run({0, 1});
    REQUIRE(pushed_plan->admission == paimon_split_decision::raw);
    CHECK_FALSE(pushed_plan->partition_pruned_empty);
    REQUIRE_FALSE(pushed_plan->raw_splits.empty());
    auto const& first_file = pushed_plan->raw_splits.front()->files.front();
    CHECK_FALSE(pushed_plan->has_deletion_index());
    CHECK(pushed_plan->dv_capacity_bytes() == 0);
    REQUIRE(first_file.pushdown_filter.has_value());
    CHECK(first_file.pushdown_filter->operation == fn::op::greater_or_equal);
    CHECK(first_file.pushdown_filter->field_id == 1);
    REQUIRE(first_file.pushdown_filter->literals.size() == 1);
    CHECK(first_file.pushdown_filter->literals.front() == lit{lit::kind::decimal12, 700});
    pushed_plan.reset();
    REQUIRE(p.retained.expired());
  }
}
#endif

TEST_CASE("Paimon credits only unused pool allowance to the host balance", "[paimon_append_plan]")
{
  namespace sm     = sirius::scan_manager;
  using budget     = paimon_query_budget;
  bool empty       = GENERATE(false, true);
  bool short_grant = GENERATE(false, true);
  CAPTURE(empty, short_grant);
  uint64_t first = empty ? 0 : 3;
  auto host      = first + 8 + 5 - short_grant;
  auto const hid = sm::memory_space_id(cucascade::memory::Tier::HOST, 0);
  budget query(host, {4, 4, 4, 4, 4}, {{4, 4, 4}, {8, 5, 4}});
  sm::test::test_reservation_provider provider;
  provider.grant_bytes = host;
  sm::preparation_ledger ledger(provider);
  std::array envelope{sm::scan_envelope{{}, {host}, true}};
  REQUIRE(ledger.admit(envelope, hid).deferred);
  query.prepare(ledger);
  auto other = query.reserve_pool(1, 8);
  std::shared_ptr<void> claim;
  if (!empty) claim = query.reserve_pool(0, first);
  query.register_plan(0, {});
  REQUIRE_THROWS_AS(query.reserve_pool(0, 1), std::logic_error);
  auto finish = [&] { query.register_plan(1, {5, 4, 5, 1}); };
  if (short_grant) {
    refuses(paimon_refusal::limit, finish);
  } else {
    finish();
    CHECK(query.available(1).host_bytes == 5);
  }

  if (!empty && !short_grant) {
    auto unsealed = detail::make_planning_pool(64, std::make_shared<int>(1));
    CHECK_FALSE(unsealed.refused());
    CHECK_THROWS_AS(unsealed.pool->Malloc(65, 64), paimon_pool_exhausted);
    CHECK(unsealed.refused());

    auto sealed = detail::make_planning_pool(64, std::make_shared<int>(1));
    sealed.seal();
    CHECK_THROWS_AS(sealed.pool->Malloc(65, 64), paimon_pool_exhausted);
    CHECK_FALSE(sealed.refused());
    auto* block = sealed.pool->Malloc(64, 64);
    REQUIRE(block != nullptr);
    CHECK_FALSE(sealed.refused());
    sealed.pool->Free(block, 64);
    CHECK(sealed.pool->CurrentUsage() == 0);

    auto run_shrink = [&](bool check_guards) {
      budget sb(256, {4, 4, 4, 4, 4}, {{256, 192, 4}});
      sm::test::test_reservation_provider sp;
      sp.grant_bytes = 256;
      sm::preparation_ledger sl(sp);
      std::array senv{sm::scan_envelope{{}, {256}, true}};
      REQUIRE(sl.admit(senv, hid).deferred);
      sb.prepare(sl);
      if (check_guards) REQUIRE_THROWS_AS(sb.shrink_pool(0, 0), std::logic_error);
      auto managed = detail::make_planning_pool(256, sb.reserve_pool(0, 256));
      auto* kept   = managed.pool->Malloc(64, 64);
      REQUIRE(kept != nullptr);
      auto const retained_bytes = managed.shrink_to_current();
      if (check_guards) {
        REQUIRE(retained_bytes == 64);
        CHECK_THROWS_AS(managed.pool->Malloc(1, 64), paimon_pool_exhausted);
        CHECK_THROWS_AS(managed.pool->Malloc(0, 64), paimon_pool_exhausted);
        CHECK_THROWS_AS(managed.pool->Realloc(kept, 64, 64, 64), paimon_pool_exhausted);
        CHECK_FALSE(managed.refused());
        REQUIRE_THROWS_AS(sb.shrink_pool(0, 257), std::logic_error);
        sb.shrink_pool(0, retained_bytes);
        REQUIRE_THROWS_AS(sb.shrink_pool(0, retained_bytes), std::logic_error);
        refuses(paimon_refusal::limit, [&] { sb.register_plan(0, {192, 4, 192, 1, 0, 65}); });
      } else {
        sb.shrink_pool(0, retained_bytes);
        sb.register_plan(0, {192, 4, 192, 1});
        CHECK(sb.available(0).host_bytes == 192);
      }
      managed.pool->Free(kept, 64);
      CHECK(managed.pool->CurrentUsage() == 0);
    };
    run_shrink(true);
    run_shrink(false);

    planner measure;
    uint64_t actual_retained = 0;
    measure.env.shrink_pool  = [&](uint64_t charge) { actual_retained = charge; };
    auto const sdk           = measure.run()->pool_usage().current_bytes;
    REQUIRE(actual_retained > sdk);
    auto const pool_cap = measure.env.limits.max_pool_bytes;
    REQUIRE(actual_retained < pool_cap);
    auto const floor = pool_cap - actual_retained;
    budget e2e_budget(pool_cap, {4, 4, 4, 4, 4}, {{pool_cap, floor, 4}});
    sm::test::test_reservation_provider e2e_provider;
    e2e_provider.grant_bytes = pool_cap;
    std::shared_ptr<paimon_append_plan const> shrunk_plan;
    {
      sm::preparation_ledger e2e_ledger(e2e_provider);
      std::array e2e_env{sm::scan_envelope{{}, {pool_cap}, true}};
      REQUIRE(e2e_ledger.admit(e2e_env, hid).deferred);
      e2e_budget.prepare(e2e_ledger);
      measure.env.reserve_pool = [&](uint64_t bytes) { return e2e_budget.reserve_pool(0, bytes); };
      measure.env.shrink_pool  = [&](uint64_t used) { e2e_budget.shrink_pool(0, used); };
      shrunk_plan              = measure.run();
      REQUIRE(shrunk_plan->dv_capacity_bytes() == 0);
      REQUIRE(shrunk_plan->pool_usage().current_bytes == sdk);
      e2e_budget.register_plan(0, {floor, 4, floor, 1});
      CHECK(e2e_budget.available(0).host_bytes == floor);
    }
    CHECK(e2e_provider.outstanding() == 1);
    shrunk_plan.reset();
    CHECK(e2e_provider.outstanding() == 0);
  }
}

TEST_CASE("Paimon layout construction and execution floors fit in either binding order",
          "[paimon_append_plan]")
{
  namespace sm            = sirius::scan_manager;
  using budget            = paimon_query_budget;
  bool layout_first       = GENERATE(false, true);
  bool short_grant        = GENERATE(false, true);
  constexpr uint64_t pool = 32;
  auto const host         = 2 * pool + 16 - short_grant;
  CAPTURE(layout_first, short_grant);
  budget query(host, {8, 8, 8, 8, 8}, {{pool, 6, 4}, {pool, 4, 4}});
  sm::test::test_reservation_provider provider;
  provider.grant_bytes = host;
  std::array<std::shared_ptr<void>, 2> pools;
  std::shared_ptr<void const> layout;
  auto request = [&](size_t i) -> sm::preparation_request {
    return {{{}, {query.host_request(i)}, true},
            [&](auto& ledger) { query.prepare(ledger); },
            [&, i](auto) {
              pools[i] = query.reserve_pool(i, pool);
              if (i == 1) layout = query.reserve_resident(i, 11);
              REQUIRE_THROWS_AS(query.available(i), std::logic_error);
              query.register_plan(
                i, i == 1 ? budget::plan_limit{4, 4, 4, 1, 6} : budget::plan_limit{6, 4, 6, 1});
            },
            [&, i]() noexcept {
              query.cancel();
              pools[i].reset();
            }};
  };
  std::array requests{request(0), request(1)};
  if (layout_first) std::swap(requests[0], requests[1]);
  auto bind = [&] {
    return sm::prepare_statement_resources(
      provider, requests, sm::memory_space_id(cucascade::memory::Tier::HOST, 0));
  };
  if (short_grant) {
    refuses(paimon_refusal::limit, bind, "Cannot protect Paimon scan progress");
    REQUIRE_THROWS_AS(query.require_ready(), std::system_error);
  } else {
    REQUIRE(bind().deferred);
    query.bind_wakeup(sm::preparation_wakeup{std::make_shared<sm::preparation_gate>()});
    auto left  = query.reserve_group(0, 6, 4);
    auto right = query.reserve_group(1, 4, 4);
    REQUIRE(left);
    REQUIRE(right);
    query.cancel();
    pools = {};
  }
  REQUIRE(layout);
  CHECK(provider.outstanding() == 1);
  layout.reset();
  CHECK(provider.outstanding() == 0);
}
}  // namespace
