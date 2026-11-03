/*
 * Copyright 2025, Sirius Contributors.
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

#include <catch.hpp>
#include <core_functions_extension.hpp>
#include <duckdb/common/error_data.hpp>
#include <duckdb/common/file_opener.hpp>
#include <duckdb/common/file_system.hpp>
#include <duckdb/execution/task_error_manager.hpp>
#include <duckdb/main/client_context.hpp>
#include <duckdb/main/client_context_state.hpp>
#include <duckdb/main/prepared_statement.hpp>
#include <duckdb/parallel/scan_read_ahead.hpp>
#include <duckdb/storage/external_file_cache/caching_file_system.hpp>
#include <op/scan/iceberg_metadata_reader.hpp>
#include <op/scan/parquet_delete_reader.hpp>
#include <parquet_extension.hpp>
#include <parquet_reader.hpp>
#include <sirius_context.hpp>
#include <utils/local_ioctx.hpp>
#include <utils/s3_backend.hpp>
// Sanitizer runtimes define operator new in the executable, bypassing LD_PRELOAD interception.
#if defined(__linux__) && !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__)
#if defined(__has_feature)
#if !__has_feature(address_sanitizer) && !__has_feature(thread_sanitizer) && \
  !__has_feature(memory_sanitizer) && !__has_feature(hwaddress_sanitizer)
#define SIRIUS_DELETE_ALLOC_PRELOAD 1
#endif
#else
#define SIRIUS_DELETE_ALLOC_PRELOAD 1
#endif
#endif
#ifndef SIRIUS_DELETE_ALLOC_PRELOAD
#define SIRIUS_DELETE_ALLOC_PRELOAD 0
#endif
#if SIRIUS_DELETE_ALLOC_PRELOAD
#include <utils/host_allocation_fault.hpp>
#include <utils/isolated_checkpoint_test.hpp>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <utility>

namespace {
using namespace sirius::op::scan;
struct delete_fixture {
  duckdb::DuckDB db{nullptr};
  duckdb::Connection connection{db};
  std::filesystem::path directory;
  std::string path;
  delete_fixture()
  {
    db.LoadStaticExtension<duckdb::CoreFunctionsExtension>();
    db.LoadStaticExtension<duckdb::ParquetExtension>();
    char temp[] = "/tmp/sirius-delete-reader-XXXXXX";
    auto name   = mkdtemp(temp);
    REQUIRE(name != nullptr);
    directory = name;
    path      = (directory / "delete's.parquet").string();
  }
  ~delete_fixture()
  {
    std::error_code ec;
    std::filesystem::remove_all(directory, ec);
  }
  void set(std::initializer_list<char const*> settings)
  {
    for (auto const* setting : settings)
      REQUIRE_FALSE(connection.Query(std::string("SET ") + setting)->HasError());
  }
  auto load(iceberg_delete_discovery const& discovery)
  {
    auto io = sirius::test::make_test_local_ioctx();
    return load_delete_payload(*connection.context, "test-table", io, discovery);
  }
  std::string write_sql(std::string const& file_path,
                        std::string const& select,
                        uint64_t row_group_size = 2048)
  {
    auto escaped = duckdb::StringUtil::Replace(file_path, "'", "''");
    auto result =
      connection.Query("COPY (" + select + ") TO '" + escaped +
                       "' (FORMAT PARQUET, ROW_GROUP_SIZE " + std::to_string(row_group_size) + ")");
    REQUIRE_FALSE(result->HasError());
    return file_path;
  }
  void write(uint64_t rows)
  {
    write_sql(path,
              "SELECT i::BIGINT AS pos, 'data.parquet' AS file_path, "
              "(i % 3)::BIGINT AS _ducklake_internal_snapshot_id FROM range(" +
                std::to_string(rows) + ") t(i)");
  }
  void read(parquet_delete_read_options const& options,
            parquet_delete_bind const& bind,
            parquet_delete_consumer const& consume)
  {
    read_parquet_delete_batches(
      *connection.context, duckdb::OpenFileInfo(path), options, bind, [&](bool) {
        return consume;
      });
  }
  void read(parquet_delete_read_options const& options,
            parquet_delete_bind const& bind,
            std::function<void(duckdb::DataChunk&)> const& consume)
  {
    read(options, bind, [&](uint64_t, duckdb::DataChunk& chunk, uint64_t) { consume(chunk); });
  }
};
struct worker_rendezvous {
  std::mutex mutex;
  std::condition_variable cv;
  std::set<std::thread::id> threads;

  bool wait_for_peer()
  {
    std::unique_lock lock(mutex);
    bool first = threads.empty();
    threads.insert(std::this_thread::get_id());
    cv.notify_all();
    if (!cv.wait_for(lock, std::chrono::seconds(10), [&] { return threads.size() == 2; }))
      throw std::runtime_error("second worker did not reach rendezvous");
    return first;
  }
};

auto position_projection = [](auto const&, uint64_t) { return std::vector<uint64_t>{0}; };
}  // namespace

TEST_CASE("Parquet deletes project reordered columns across row groups", "[parquet_delete_reader]")
{
  delete_fixture f;
  REQUIRE_FALSE(f.connection.Query("SET threads=1")->HasError());
  REQUIRE_FALSE(f.connection.Query("SET async_threads=2")->HasError());
  REQUIRE_FALSE(f.connection.Query("SET read_ahead_depth=2")->HasError());
  REQUIRE_FALSE(f.connection.Query("SET disable_parquet_prefetching=false")->HasError());
  f.write(10000);
  uint64_t count = 0, batches = 0;
  read_parquet_delete_batches(
    *f.connection.context,
    duckdb::OpenFileInfo(f.path),
    {},
    [](auto const& columns, uint64_t rows) {
      REQUIRE(rows == 10000);
      REQUIRE(columns[0].name == "pos");
      REQUIRE(columns[0].type == duckdb::LogicalType::BIGINT);
      return std::vector<uint64_t>{1, 0, 2};
    },
    [&](bool ordered) {
      REQUIRE(ordered);
      return [&](uint64_t offset, duckdb::DataChunk& chunk, uint64_t row_group) {
        REQUIRE(offset == count);
        ++batches;
        REQUIRE(chunk.ColumnCount() == 3);
        for (duckdb::idx_t i = 0; i < chunk.size(); ++i) {
          REQUIRE(chunk.GetValue(0, i).GetValue<std::string>() == "data.parquet");
          REQUIRE(chunk.GetValue(1, i).GetValue<int64_t>() == int64_t(count));
          REQUIRE(chunk.GetValue(2, i).GetValue<int64_t>() == int64_t(count % 3));
          REQUIRE(row_group == count / 2048);
          ++count;
        }
      };
    });
  REQUIRE(count == 10000);
  REQUIRE(batches > 1);
}

TEST_CASE("Parquet delete workers claim each group once and propagate consumer failures",
          "[parquet_delete_reader]")
{
  delete_fixture f;
  f.write(10000);
  REQUIRE_FALSE(f.connection.Query("SET threads=2")->HasError());
  const bool fail = GENERATE(false, true);
  size_t workers  = 0;
  REQUIRE_FALSE(f.connection.Query("SET disable_parquet_prefetching=true")->HasError());
  struct task_exit : duckdb::ClientContextState {
    std::promise<void> first_exit;
    std::once_flag once;
    void OnTaskStop(duckdb::ClientContext&) override
    {
      std::call_once(once, [&] { first_exit.set_value(); });
    }
  };
  auto& states = *f.connection.context->registered_state;
  auto exit    = states.GetOrCreate<task_exit>("delete_task_exit");
  auto stopped = exit->first_exit.get_future();
  worker_rendezvous rendezvous;
  std::atomic<unsigned> consumed{0};
  parquet_delete_read_options options;
  options.after_decode_for_testing = [&] {
    // Hold one decoded batch until its peer has published the consumer error.
    if (!rendezvous.wait_for_peer() && fail &&
        stopped.wait_for(std::chrono::seconds(10)) != std::future_status::ready)
      throw std::runtime_error("failing decoder did not exit");
  };
  worker_rendezvous consumers;
  std::vector<int64_t> positions[2];
  std::atomic<bool> wrong_group{false};
  auto scan = [&] {
    read_parquet_delete_batches(
      *f.connection.context,
      duckdb::OpenFileInfo(f.path),
      options,
      position_projection,
      [&](bool ordered) {
        REQUIRE_FALSE(ordered);
        auto worker = workers++;
        REQUIRE(worker < 2);
        return [&, worker](uint64_t offset, duckdb::DataChunk& chunk, uint64_t row_group) {
          if (fail) {
            ++consumed;
            throw std::runtime_error("consumer failed");
          }
          if (positions[worker].empty()) consumers.wait_for_peer();
          if (chunk.GetValue(0, 0).GetValue<uint64_t>() != offset)
            throw std::runtime_error("incorrect physical batch offset");
          for (duckdb::idx_t i = 0; i < chunk.size(); ++i) {
            positions[worker].push_back(chunk.GetValue(0, i).GetValue<int64_t>());
            // The fixture writes row groups of 2048 rows.
            if (row_group != uint64_t(positions[worker].back()) / 2048) wrong_group = true;
          }
        };
      });
  };
  if (fail) {
    REQUIRE_THROWS_WITH(scan(), Catch::Matchers::ContainsSubstring("consumer failed"));
    REQUIRE(consumed == 1);
  } else {
    scan();
    REQUIRE(consumers.threads.size() == 2);
    REQUIRE_FALSE(wrong_group);
    positions[0].insert(positions[0].end(), positions[1].begin(), positions[1].end());
    std::sort(positions[0].begin(), positions[0].end());
    REQUIRE(positions[0].size() == 10000);
    for (int64_t i = 0; i < 10000; ++i)
      REQUIRE(positions[0][i] == i);
  }
  REQUIRE(workers == 2);
  REQUIRE(rendezvous.threads.size() == 2);
  states.Remove("delete_task_exit");
}

TEST_CASE("Parquet deletes reject inconsistent footer row counts before creating consumers",
          "[parquet_delete_reader]")
{
  delete_fixture f;
  REQUIRE_FALSE(f.connection.Query("SET parquet_metadata_cache=true")->HasError());
  f.write(4096);
  duckdb::OpenFileInfo file(f.path);
  auto& context = *f.connection.context;
  duckdb::ParquetReader reader(context, file, duckdb::ParquetOptions(context));
  REQUIRE(reader.NumRowGroups() == 2);
  auto cached = duckdb::ParquetReader::GetMetadataCacheEntry(context, file);
  REQUIRE(cached);
  auto metadata      = duckdb::make_uniq<duckdb_parquet::FileMetaData>(*cached->metadata);
  metadata->num_rows = 2048;
  cached->metadata   = std::move(metadata);
  size_t factories   = 0;
  REQUIRE_THROWS_WITH(read_parquet_delete_batches(context,
                                                  file,
                                                  {},
                                                  position_projection,
                                                  [&](bool) {
                                                    ++factories;
                                                    return
                                                      [](uint64_t, duckdb::DataChunk&, uint64_t) {};
                                                  }),
                      Catch::Matchers::ContainsSubstring("exceed footer count"));
  CHECK(factories == 0);
}

TEST_CASE("Parquet deletes drain workers before choosing the original error",
          "[parquet_delete_reader]")
{
  delete_fixture f;
  f.write(4096);
  REQUIRE_FALSE(f.connection.Query("SET threads=2")->HasError());
  REQUIRE_FALSE(f.connection.Query("SET disable_parquet_prefetching=true")->HasError());
  struct task_failure : duckdb::ClientContextState {
    bool also_fail_consumer = false;
    std::atomic<unsigned> starts{0};
    std::promise<void> consuming;
    void OnTaskStart(duckdb::ClientContext&) override
    {
      if (also_fail_consumer) {
        if (starts++ == 0) return;
        if (consuming.get_future().wait_for(std::chrono::seconds(10)) != std::future_status::ready)
          throw std::runtime_error("consumer did not start");
      }
      throw std::runtime_error("executor task failed");
    }
  };
  auto& states              = *f.connection.context->registered_state;
  auto state                = states.GetOrCreate<task_failure>("delete_test");
  state->also_fail_consumer = GENERATE(false, true);
  auto scan                 = [&] {
    f.read({}, position_projection, [&](auto&) {
      state->consuming.set_value();
      throw std::logic_error("original consumer error");
    });
  };
  if (state->also_fail_consumer) {
    REQUIRE_THROWS_AS(scan(), std::logic_error);
  } else {
    REQUIRE_THROWS_WITH(scan(), Catch::Matchers::ContainsSubstring("executor task failed"));
  }
  states.Remove("delete_test");
  REQUIRE_NOTHROW(f.read({}, position_projection, [](auto&) {}));
}

TEST_CASE("Parquet deletes validate empty files and binding claims", "[parquet_delete_reader]")
{
  delete_fixture f;
  REQUIRE_FALSE(f.connection.Query("SET threads=1")->HasError());
  f.write(0);
  uint64_t batches = 0;
  f.read({}, position_projection, [&](auto&) { ++batches; });
  REQUIRE(batches == 0);
  parquet_delete_read_options options;
  options.expected_size = std::filesystem::file_size(f.path) + 1;
  REQUIRE_THROWS(f.read(options, position_projection, [](auto&) {}));
  options.expected_size.reset();
  options.expected_footer_size = 0;
  REQUIRE_THROWS(f.read(options, position_projection, [](auto&) {}));
  REQUIRE_THROWS(
    f.read({}, [](auto const&, auto) { return std::vector<uint64_t>{99}; }, [](auto&) {}));
  REQUIRE_THROWS(
    f.read({}, [](auto const&, auto) { return std::vector<uint64_t>{0, 0}; }, [](auto&) {}));
}

TEST_CASE("Parquet deletes stop before open and between batches", "[parquet_delete_reader]")
{
  delete_fixture f;
  REQUIRE_FALSE(f.connection.Query("SET threads=1")->HasError());
  std::atomic<bool> cancelled{true};
  parquet_delete_read_options options;
  options.check_stop = [&] {
    if (cancelled) throw std::runtime_error("cancelled");
  };
  REQUIRE_THROWS_WITH(f.read(options, position_projection, [](auto&) {}), "cancelled");
  f.write(10000);
  cancelled        = false;
  uint64_t batches = 0;
  REQUIRE_THROWS_WITH(f.read(options,
                             position_projection,
                             [&](auto&) {
                               ++batches;
                               cancelled = true;
                             }),
                      "cancelled");
  REQUIRE(batches == 1);
  cancelled = false;
  REQUIRE_NOTHROW(f.read(options, position_projection, [](auto&) {}));
  f.connection.context->Interrupt();
  REQUIRE_THROWS(f.read({}, position_projection, [](auto&) {}));
  f.connection.context->ClearInterrupt();
}

TEST_CASE("Parquet deletes reject changes and release handles after consumer failure",
          "[parquet_delete_reader]")
{
  delete_fixture f;
  REQUIRE_FALSE(f.connection.Query("SET threads=1")->HasError());
  f.write(10000);
  REQUIRE_THROWS(f.read({}, position_projection, [&](auto&) {
    std::ofstream changed(f.path, std::ios::binary | std::ios::app);
    changed.put('x');
  }));
  std::filesystem::remove(f.path);
  f.write(10000);
  REQUIRE_THROWS_WITH(f.read({},
                             position_projection,
                             [](auto&) { throw std::runtime_error("consumer budget exhausted"); }),
                      "consumer budget exhausted");
  REQUIRE_NOTHROW(f.read({}, position_projection, [](auto&) {}));
}

TEST_CASE("Iceberg consumes shared Parquet batches and rejects malformed positions",
          "[parquet_delete_reader][iceberg]")
{
  delete_fixture f;
  f.write(10000);
  auto io = sirius::test::make_test_local_ioctx();
  iceberg_delete_discovery discovery;
  discovery.positional_delete_files.push_back(f.path);
  auto result = load_delete_payload(*f.connection.context, "test-table", io, discovery);
  REQUIRE(result->positional_deletes.size() == 1);
  std::vector<int64_t> ascending(10000);
  std::iota(ascending.begin(), ascending.end(), 0);
  REQUIRE(result->positional_deletes.at("data.parquet") == ascending);
  REQUIRE(result->position_sets_sorted == 0);

  // With an order, this delete file at sequence 2, stored under partition 1, keeps the positions
  // of a live data file of that partition that is not newer than it.
  auto const ordered = [&](std::string const& live, uint32_t partition, int64_t newer = 0) {
    position_delete_order order;
    order.delete_files      = {2};
    order.delete_partitions = {1};
    order.data_files        = {{live, partition}};
    if (newer) order.newer_data_files.emplace(live, newer);
    discovery.position_order = std::move(order);
    return load_delete_payload(*f.connection.context, "test-table", io, discovery);
  };
  CHECK(ordered("data.parquet", 1)->positional_deletes.at("data.parquet").size() == 10000);
  CHECK(ordered("data.parquet", 1, 2)->positional_deletes.at("data.parquet").size() == 10000);
  CHECK(ordered("data.parquet", 1, 3)->positional_deletes.empty());
  CHECK(ordered("data.parquet", 2)->positional_deletes.empty());
  // No live data file has the name, whatever path it fits by suffix: the positions are dropped.
  CHECK(ordered("/t/data.parquet", 1)->positional_deletes.empty());
  discovery.position_order.reset();

  // One file can itself be unordered, even across row groups.
  std::filesystem::remove(f.path);
  f.write_sql(
    f.path, "SELECT 'data.parquet' AS file_path, (9999 - i)::BIGINT AS pos FROM range(10000) t(i)");
  result = f.load(discovery);
  REQUIRE(result->positional_deletes.at("data.parquet") == ascending);
  REQUIRE(result->position_sets_sorted == 1);

  for (auto expression : {"NULL::BIGINT", "'bad'::VARCHAR"}) {
    std::filesystem::remove(f.path);
    f.write_sql(f.path,
                "SELECT 'data.parquet' AS file_path, " + std::string(expression) + " AS pos");
    REQUIRE_THROWS(load_delete_payload(*f.connection.context, "test-table", io, discovery));
  }
}

TEST_CASE("Iceberg groups alternating paths once per row group and merges in file order",
          "[parquet_delete_reader][iceberg]")
{
  position_delete_run_builder worker;
  worker.positions_of(2, "a").push_back(6);
  worker.positions_of(2, "b").push_back(7);
  worker.positions_of(2, "a").push_back(8);
  worker.positions_of(3, "a").push_back(9);
  REQUIRE(worker.runs.size() == 3);
  REQUIRE(worker.runs.front().positions == std::vector<int64_t>{6, 8});
  REQUIRE(worker.runs.back().row_group == 3);

  // Another worker finished the earlier group last. Merging must not sort the positions.
  worker.runs.push_back({0, "a", {4, 1}});
  worker.runs.push_back({1, "b", {5}});
  worker.runs.push_back({4, "empty", {}});
  std::unordered_map<std::string, std::vector<int64_t>> positions{{"a", {-3}}};
  append_position_delete_runs(std::move(worker.runs), positions);
  REQUIRE(positions.at("a") == std::vector<int64_t>{-3, 4, 1, 6, 8, 9});
  REQUIRE(positions.at("b") == std::vector<int64_t>{5, 7});
  REQUIRE_FALSE(positions.contains("empty"));
}

// A remote-shaped filesystem with per-open version tags and conditional reads.
// No device/inode metadata: this exercises the same branch as HTTP/S3.
namespace {
class delete_remote_fs : public duckdb::FileSystem {
 public:
  struct remote_handle : duckdb::FileHandle {
    remote_handle(delete_remote_fs& fs, std::string path, duckdb::FileOpenFlags flags)
      : FileHandle(fs, std::move(path), flags), owner(fs), generation(fs.generation)
    {
      ++owner.live_handles;
    }
    ~remote_handle() override { --owner.live_handles; }
    void Close() override {}
    delete_remote_fs& owner;
    uint64_t generation;
  };
  std::function<void(std::string const&)> on_open;
  std::function<void(std::string const&, int64_t, duckdb::idx_t)> on_read;
  std::string bytes;
  duckdb::timestamp_t last_modified{0};
  uint64_t generation = 1;
  std::atomic<int> live_handles{0};
  bool versioned                          = true;
  duckdb::ClientContext* expected_context = nullptr;
  explicit delete_remote_fs(std::string const& path)
  {
    std::ifstream input(path, std::ios::binary);
    bytes.assign(std::istreambuf_iterator<char>(input), {});
  }
  bool is_data_read(int64_t count, duckdb::idx_t offset) const
  {
    auto const footer_size =
      duckdb::Load<uint32_t>(duckdb::const_data_ptr_cast(bytes.data() + bytes.size() - 8));
    return offset + static_cast<duckdb::idx_t>(count) < bytes.size() - footer_size - 8;
  }
  duckdb::unique_ptr<duckdb::FileHandle> OpenFile(
    std::string const& path,
    duckdb::FileOpenFlags flags,
    duckdb::optional_ptr<duckdb::FileOpener> opener) override
  {
    if (duckdb::FileOpener::TryGetClientContext(opener).get() != expected_context)
      throw duckdb::IOException("Wrong caller context");
    auto handle = duckdb::make_uniq<remote_handle>(*this, path, flags);
    if (on_open) on_open(path);
    return handle;
  }
  void Read(duckdb::FileHandle& h, void* buffer, int64_t count, duckdb::idx_t offset) override
  {
    if (on_read) on_read(h.path, count, offset);
    auto& handle = static_cast<remote_handle&>(h);
    if (handle.generation != generation) throw duckdb::IOException("Remote precondition failed");
    if (count < 0 || offset > bytes.size() || uint64_t(count) > bytes.size() - offset)
      throw duckdb::IOException("Remote short read");
    std::memcpy(buffer, bytes.data() + offset, count);
  }
  int64_t GetFileSize(duckdb::FileHandle&) override { return bytes.size(); }
  duckdb::timestamp_t GetLastModifiedTime(duckdb::FileHandle&) override { return last_modified; }
  std::string GetVersionTag(duckdb::FileHandle& h) override
  {
    return versioned ? std::to_string(static_cast<remote_handle&>(h).generation) : "";
  }
  duckdb::FileType GetFileType(duckdb::FileHandle&) override
  {
    return duckdb::FileType::FILE_TYPE_REGULAR;
  }
  bool CanHandleFile(std::string const& path) override
  {
    return path.starts_with("delete-remote://");
  }
  bool CanSeek() override { return true; }
  bool OnDiskFile(duckdb::FileHandle&) override { return false; }
  std::string GetName() const override { return "delete-remote"; }
};

class footer_cache_probe_fs final : public delete_remote_fs {
 public:
  footer_cache_probe_fs(std::string const& path, bool bypass)
    : delete_remote_fs(path), bypass_(bypass)
  {
  }

  duckdb::optional<duckdb::timestamp_t> GetCacheValidUntil(duckdb::FileHandle&) override
  {
    if (bypass_) { return duckdb::timestamp_t::ninfinity(); }
    return {};
  }

  bool CanHandleFile(std::string const& path) override
  {
    return path.starts_with("https://footer-cache-probe/");
  }
  bool IsManuallySet() override { return true; }
  std::string GetName() const override { return "footer-cache-probe"; }
  duckdb::vector<duckdb::OpenFileInfo> Glob(std::string const& path, duckdb::FileOpener*) override
  {
    return {duckdb::OpenFileInfo(path)};
  }

  void Read(duckdb::FileHandle& handle, void* buffer, int64_t count, duckdb::idx_t offset) override
  {
    {
      std::lock_guard guard(mutex_);
      reads.emplace_back(offset, count);
    }
    delete_remote_fs::Read(handle, buffer, count, offset);
  }

  std::vector<std::pair<duckdb::idx_t, int64_t>> reads;

 private:
  bool bypass_;
  std::mutex mutex_;
};

int64_t cached_probe_bytes(duckdb::Connection& connection, std::string const& path)
{
  auto result = connection.Query(
    "SELECT coalesce(sum(nr_bytes), 0)::BIGINT FROM duckdb_external_file_cache() WHERE path = '" +
    path + "'");
  REQUIRE_FALSE(result->HasError());
  REQUIRE(result->RowCount() == 1);
  return result->Collection().GetValue(0, 0).GetValue<int64_t>();
}
}  // namespace

TEST_CASE("Footer cache deadline probe distinguishes exact reads from whole-file caching",
          "[parquet_delete_reader][httpfs_efc_probe]")
{
  auto const bypass   = GENERATE(false, true);
  auto const validate = GENERATE(false, true);
  CAPTURE(bypass, validate);
  delete_fixture f;
  f.write(10000);
  REQUIRE_FALSE(f.connection.Query("SET threads=1")->HasError());
  REQUIRE_FALSE(f.connection.Query("SET enable_external_file_cache=true")->HasError());
  REQUIRE_FALSE(f.connection
                  .Query(std::string{"SET validate_external_file_cache="} +
                         (validate ? "'VALIDATE_ALL'" : "'NO_VALIDATION'"))
                  ->HasError());
  auto fs                 = duckdb::make_uniq<footer_cache_probe_fs>(f.path, bypass);
  auto& remote            = *fs;
  remote.expected_context = f.connection.context.get();
  f.db.GetFileSystem().RegisterSubSystem(std::move(fs));
  f.path = "https://footer-cache-probe/deletes.parquet";
  REQUIRE(duckdb::FileSystem::IsRemoteFile(f.path));
  REQUIRE(remote.bytes.size() > 8);
  REQUIRE(remote.bytes.size() < 2 * 1024 * 1024);

  auto caching_fs = duckdb::CachingFileSystem::Get(*f.connection.context);
  auto handle =
    caching_fs.OpenFile(duckdb::OpenFileInfo{f.path}, duckdb::FileFlags::FILE_FLAGS_READ);
  auto const offset = remote.bytes.size() - 8;
  auto pin          = handle->Read(8, offset);
  std::array<char, 8> trailer{};
  pin.CopyTo(duckdb::data_ptr_cast(trailer.data()), trailer.size());
  CHECK(std::string(trailer.data(), trailer.size()) == remote.bytes.substr(offset));
  REQUIRE(remote.reads.size() == 1);
  CHECK(remote.reads.front().first == (bypass ? offset : 0));
  CHECK(remote.reads.front().second == (bypass ? 8 : int64_t(remote.bytes.size())));
  CHECK(cached_probe_bytes(f.connection, f.path) == (bypass ? 0 : int64_t(remote.bytes.size())));
  auto const identity = handle->GetFileHandle()->Stats();
  if (bypass) {
    REQUIRE(identity.cache_valid_until);
    CHECK(*identity.cache_valid_until == duckdb::timestamp_t::ninfinity());
  } else {
    CHECK_FALSE(identity.cache_valid_until);
  }
  CHECK(remote.GetVersionTag(*handle->GetFileHandle()) == "1");
  CHECK(remote.GetFileSize(*handle->GetFileHandle()) == int64_t(remote.bytes.size()));
}

TEST_CASE("Footer cache deadline probe preserves Parquet binding and delete identity checks",
          "[parquet_delete_reader][httpfs_efc_probe]")
{
  auto const bypass = GENERATE(false, true);
  CAPTURE(bypass);
  delete_fixture f;
  f.write(10000);
  REQUIRE_FALSE(f.connection.Query("SET threads=1")->HasError());
  REQUIRE_FALSE(f.connection.Query("SET enable_external_file_cache=true")->HasError());
  REQUIRE_FALSE(f.connection.Query("SET validate_external_file_cache='NO_VALIDATION'")->HasError());
  auto fs                 = duckdb::make_uniq<footer_cache_probe_fs>(f.path, bypass);
  auto& remote            = *fs;
  remote.expected_context = f.connection.context.get();
  f.db.GetFileSystem().RegisterSubSystem(std::move(fs));
  f.path = "https://footer-cache-probe/deletes.parquet";

  auto prepared = f.connection.Prepare("SELECT pos FROM read_parquet('" + f.path + "')");
  INFO((prepared->HasError() ? prepared->GetError() : ""));
  REQUIRE_FALSE(prepared->HasError());
  uint64_t rows = 0;
  f.read({}, position_projection, [&](auto& chunk) { rows += chunk.size(); });
  CHECK(rows == 10000);
  CHECK(cached_probe_bytes(f.connection, f.path) == (bypass ? 0 : int64_t(remote.bytes.size())));
  REQUIRE_THROWS_WITH(f.read(
                        {},
                        [&](auto const&, uint64_t) {
                          ++remote.generation;
                          return std::vector<uint64_t>{0};
                        },
                        [](auto&) { FAIL("replacement must be rejected before consuming rows"); }),
                      Catch::Matchers::ContainsSubstring("object changed"));
}

TEST_CASE("Remote Parquet deletes honor read-ahead settings with one decode worker",
          "[parquet_delete_reader][remote]")
{
  delete_fixture f;
  f.write(10000);
  REQUIRE_FALSE(f.connection.Query("SET threads=1")->HasError());
  auto mode =
    std::string(GENERATE("enabled", "no_async_threads", "zero_depth", "disable_prefetch"));
  CAPTURE(mode);
  REQUIRE_FALSE(
    f.connection.Query(mode == "no_async_threads" ? "SET async_threads=0" : "SET async_threads=2")
      ->HasError());
  REQUIRE_FALSE(
    f.connection.Query(mode == "zero_depth" ? "SET read_ahead_depth=0" : "SET read_ahead_depth=2")
      ->HasError());
  if (mode == "disable_prefetch")
    REQUIRE_FALSE(f.connection.Query("SET disable_parquet_prefetching=true")->HasError());
  REQUIRE_FALSE(f.connection.Query("SET enable_external_file_cache=false")->HasError());
  std::atomic<bool> scanning{false};
  std::atomic<unsigned> reads{0};
  std::promise<void> second_read;
  auto overlap            = second_read.get_future();
  auto fs                 = duckdb::make_uniq<delete_remote_fs>(f.path);
  auto& remote            = *fs;
  remote.expected_context = f.connection.context.get();
  const auto caller       = std::this_thread::get_id();
  remote.on_read          = [&](auto const&, auto, auto) {
    if (!scanning) return;
    auto n = ++reads;
    if (mode != "enabled") {
      if (std::this_thread::get_id() != caller)
        throw std::runtime_error("disabled read-ahead issued a background read");
      return;
    }
    if (n == 1 && overlap.wait_for(std::chrono::seconds(10)) != std::future_status::ready)
      throw std::runtime_error("second range read did not start");
    if (n == 2) second_read.set_value();
  };
  f.db.GetFileSystem().RegisterSubSystem(std::move(fs));
  f.path         = "delete-remote://bucket/deletes.parquet";
  uint64_t count = 0;
  f.read(
    {},
    [&](auto const&, uint64_t) {
      scanning = true;
      return std::vector<uint64_t>{0};
    },
    [&](duckdb::DataChunk& chunk) {
      for (duckdb::idx_t i = 0; i < chunk.size(); ++i) {
        REQUIRE(chunk.GetValue(0, i).GetValue<int64_t>() == int64_t(count));
        ++count;
      }
    });
  REQUIRE(count == 10000);
  REQUIRE(reads >= 2);
  REQUIRE(remote.live_handles == 0);

  std::atomic<bool> cancelled{false};
  parquet_delete_read_options options;
  options.check_stop = [&] {
    if (cancelled) throw duckdb::InterruptException();
  };
  REQUIRE_THROWS_AS(f.read(options, position_projection, [&](auto&) { cancelled = true; }),
                    duckdb::InterruptException);
  REQUIRE(cancelled);
  REQUIRE(remote.live_handles == 0);
}

TEST_CASE("Remote Parquet deletes preserve caller context and native filesystem support",
          "[parquet_delete_reader][remote]")
{
  delete_fixture f;
  f.write(10000);
  auto fs                 = duckdb::make_uniq<delete_remote_fs>(f.path);
  auto& remote            = *fs;
  remote.expected_context = f.connection.context.get();
  f.db.GetFileSystem().RegisterSubSystem(std::move(fs));
  f.path = "delete-remote://bucket/deletes.parquet";
  SECTION("versioned remote object") {}
  SECTION("unversioned remote object remains readable") { remote.versioned = false; }
  auto io = sirius::test::make_test_local_ioctx();
  iceberg_delete_discovery discovery;
  discovery.positional_delete_files.push_back(f.path);
  auto result = load_delete_payload(*f.connection.context, "remote-table", io, discovery);
  REQUIRE(result->positional_deletes.at("data.parquet").size() == 10000);
  REQUIRE(remote.live_handles == 0);
}

TEST_CASE("Iceberg sorts only unordered position sets across batches",
          "[parquet_delete_reader][iceberg]")
{
  delete_fixture f;
  f.set({"threads=2"});
  iceberg_delete_discovery files;
  // Five files make two full batches and a tail. Only path 'a' is out of order.
  auto add = [&](std::string const& values) {
    auto name = std::to_string(files.positional_delete_files.size()) + ".parquet";
    files.positional_delete_files.push_back(
      f.write_sql((f.directory / name).string(),
                  "SELECT p AS file_path, v::BIGINT AS pos FROM (VALUES " + values + ") t(p, v)"));
  };
  add("('a', 9), ('b', 90)");
  add("('a', 1), ('b', 91)");
  add("('a', 2), ('b', 92), ('a', 2)");
  add("('a', -1), ('b', 93)");
  add("('b', 94), ('a', 3)");

  auto const filtered = GENERATE(false, true);
  CAPTURE(filtered);
  if (filtered) {
    files.position_order = position_delete_order{
      .delete_files      = {5, 4, 6, 1, 2},
      .newer_data_files  = {{"a", 5}, {"b", 2}},
      .delete_partitions = {1, 1, 1, 2, 2},
      .data_files        = {{"a", 1}, {"b", 2}},
    };
  }
  using positions     = std::unordered_map<std::string, std::vector<int64_t>>;
  auto const expected = filtered
                          ? positions{{"a", {2, 2, 9}}, {"b", {94}}}
                          : positions{{"a", {-1, 1, 2, 2, 3, 9}}, {"b", {90, 91, 92, 93, 94}}};
  auto result         = f.load(files);
  REQUIRE(result->positional_deletes == expected);
  REQUIRE(result->position_sets_sorted == 1);
  f.set({"threads=1"});
  REQUIRE(f.load(files)->positional_deletes == expected);
}

namespace {
// Each URI below has the same Parquet contents. Separate names make opens observable per file.
constexpr char file_a[] = "delete-remote://bucket/a.parquet";
constexpr char file_b[] = "delete-remote://bucket/b.parquet";
constexpr char file_c[] = "delete-remote://bucket/c.parquet";
constexpr char file_d[] = "delete-remote://bucket/d.parquet";

[[noreturn]] void throw_io(int code, std::string const& message)
{
  throw duckdb::IOException({{"errno", std::to_string(code)}}, "%s", message);
}

struct test_event {
  std::promise<void> promise;
  std::shared_future<void> ready = promise.get_future();
  std::once_flag once;
  void signal()
  {
    std::call_once(once, [&] { promise.set_value(); });
  }
  void wait(char const* message) const
  {
    if (ready.wait_for(std::chrono::seconds(5)) != std::future_status::ready)
      throw std::runtime_error(message);
  }
};

struct scan_tasks final : duckdb::ClientContextState {
  std::function<void()> on_start, on_stop;
  std::atomic<std::thread::id> watched{};
  test_event finished;

  void watch_current() { watched = std::this_thread::get_id(); }
  void OnTaskStart(duckdb::ClientContext&) override
  {
    if (on_start) on_start();
  }
  void OnTaskStop(duckdb::ClientContext&) override
  {
    if (on_stop) on_stop();
    if (watched == std::this_thread::get_id()) { finished.signal(); }
  }
};

struct remote_scan : delete_fixture {
  delete_remote_fs* fs;
  explicit remote_scan(uint64_t rows = 1)
  {
    set({"threads=2", "debug_file_descriptor_limit=32", "enable_external_file_cache=false"});
    write(rows);
    auto remote          = duckdb::make_uniq<delete_remote_fs>(path);
    fs                   = remote.get();
    fs->expected_context = connection.context.get();
    db.GetFileSystem().RegisterSubSystem(std::move(remote));
    path = file_a;
  }
  scan_tasks& tasks()
  {
    return *connection.context->registered_state->GetOrCreate<scan_tasks>("delete_scan");
  }
  auto positions(std::vector<std::string> files)
  {
    auto result = load({.positional_delete_files = std::move(files)});
    return result->positional_deletes.at("data.parquet");
  }
};
}  // namespace

TEST_CASE("Iceberg propagates a failed serial retry without a third attempt",
          "[parquet_delete_reader][iceberg][remote]")
{
  auto const retry_error = GENERATE(ENFILE, EIO);
  CAPTURE(retry_error);
  remote_scan f;
  int attempts  = 0;
  f.fs->on_open = [&](auto const& file) {
    if (file == file_b) throw_io(EIO, "later file");
    if (++attempts == 1) throw_io(EMFILE, "out of handles");
    throw_io(retry_error, "retry failed");
  };
  REQUIRE_THROWS_WITH(f.positions({file_a, file_b}),
                      Catch::Matchers::ContainsSubstring("retry failed"));
  REQUIRE(attempts == 2);
  REQUIRE(f.fs->live_handles == 0);
}

TEST_CASE("Iceberg retries native descriptor errors independently for each delete file",
          "[parquet_delete_reader][iceberg][remote]")
{
  remote_scan f;
  std::atomic<int> a{0}, b{0};
  f.fs->on_open = [&](auto const& file) {
    auto& opens = file == file_a ? a : b;
    if (++opens == 1)
      throw std::system_error(file == file_a ? EMFILE : ENFILE, std::system_category(), "open");
  };
  REQUIRE(f.positions({file_a, file_b}) == std::vector<int64_t>{0, 0});
  // Each file fails once, then opens its metadata and scan handles.
  REQUIRE((a == 3 && b == 3));
  REQUIRE(f.fs->live_handles == 0);
  REQUIRE(duckdb::ReadAheadOpenFile::Count() == 0);
}

TEST_CASE("Iceberg rejects a replacement between delete file attempts",
          "[parquet_delete_reader][iceberg][remote]")
{
  remote_scan f;
  int opens     = 0;
  f.fs->on_open = [&](auto const&) {
    if (++opens == 2) {  // The footer was read, but the scan handle could not open.
      ++f.fs->generation;
      throw_io(EMFILE, "out of handles");
    }
  };
  REQUIRE_THROWS_WITH(f.positions({file_a}), Catch::Matchers::ContainsSubstring("object changed"));
  REQUIRE(opens == 3);
  REQUIRE(f.fs->live_handles == 0);
}

TEST_CASE("Iceberg does not retry the first error from a split DuckDB read",
          "[parquet_delete_reader][iceberg][remote]")
{
  remote_scan f;
  duckdb::TaskErrorManager errors;
  for (int code : {EMFILE, EIO})
    errors.PushError(duckdb::IOException({{"errno", std::to_string(code)}}, "block failed"));
  int reads     = 0;
  f.fs->on_read = [&](auto const&, auto, auto) {
    if (++reads == 1) errors.ThrowException();
  };
  REQUIRE_THROWS_WITH(f.positions({file_a}), Catch::Matchers::ContainsSubstring("block failed"));
  REQUIRE(reads == 1);
  REQUIRE(f.fs->live_handles == 0);
}

TEST_CASE("Iceberg propagates native I/O errors without reopening the delete file",
          "[parquet_delete_reader][iceberg][remote]")
{
  remote_scan f;
  int opens     = 0;
  f.fs->on_open = [&](auto const&) {
    ++opens;
    throw std::system_error(EIO, std::system_category(), "open");
  };
  REQUIRE_THROWS_AS(f.positions({file_a}), std::system_error);
  REQUIRE(opens == 1);
  REQUIRE(f.fs->live_handles == 0);
}

TEST_CASE("Query cancellation takes precedence over Iceberg delete file errors",
          "[parquet_delete_reader][iceberg][remote]")
{
  remote_scan f;
  auto& context = *f.connection.context;
  SECTION("another file is still reading when the first file fails")
  {
    auto& tasks = f.tasks();
    test_event b_reading;
    f.fs->on_read = [&](auto const& file, auto, auto) {
      if (file == file_a) {
        b_reading.wait("B never started reading");
        tasks.watch_current();
        throw_io(EIO, "A failed");
      }
      b_reading.signal();
      tasks.finished.wait("A never finished");
      context.Interrupt();
    };
    REQUIRE_THROWS_AS(f.positions({file_a, file_b}), duckdb::InterruptException);
  }
  SECTION("the retry fails while the query is being cancelled")
  {
    int opens     = 0;
    f.fs->on_open = [&](auto const&) {
      if (++opens == 1) throw_io(EMFILE, "descriptor limit");
      context.Interrupt();
      throw_io(EIO, "retry failed");
    };
    REQUIRE_THROWS_AS(f.positions({file_a}), duckdb::InterruptException);
    REQUIRE(opens == 2);
  }
  REQUIRE(context.IsInterrupted());
  context.ClearInterrupt();
  REQUIRE(f.fs->live_handles == 0);
  REQUIRE(duckdb::ReadAheadOpenFile::Count() == 0);
}

TEST_CASE("Iceberg lets the other delete file finish before retrying or failing the batch",
          "[parquet_delete_reader][iceberg][remote]")
{
  auto const code = GENERATE(0, ENOENT, EMFILE, ENFILE);
  CAPTURE(code);
  remote_scan f;
  auto& tasks = f.tasks();
  test_event b_reading;
  std::atomic<int> a_opens{0}, b_opens{0}, c_opens{0}, d_opens{0};
  f.fs->on_open = [&](auto const& file) {
    if (file == file_a) {
      if (++a_opens == 2 && code && f.fs->live_handles != 1)
        throw std::runtime_error("A retried before B closed");
    } else if (file == file_b) {
      ++b_opens;
    } else {
      auto& opens = file == file_c ? c_opens : d_opens;
      ++opens;
      if (code && duckdb::ReadAheadOpenFile::Count() != 1)
        throw std::runtime_error("later batches must run serially after descriptor exhaustion");
    }
  };
  // Hold B inside a real read until A has published its outcome.
  f.fs->on_read = [&](auto const& file, auto, auto) {
    if (file == file_a && a_opens == 1) {
      b_reading.wait("B did not read concurrently");
      tasks.watch_current();
      if (code) throw_io(code, "A failed");
    } else if (file == file_b) {
      b_reading.signal();
      tasks.finished.wait("A did not finish");
    }
  };
  auto load = [&] { return f.positions({file_a, file_b, file_c, file_d}); };
  if (code == ENOENT) {
    REQUIRE_THROWS_WITH(load(), Catch::Matchers::ContainsSubstring("A failed"));
    REQUIRE(a_opens == 1);
    REQUIRE((c_opens == 0 && d_opens == 0));
  } else {
    REQUIRE(load() == std::vector<int64_t>{0, 0, 0, 0});
    REQUIRE((c_opens == 2 && d_opens == 2));
    REQUIRE(a_opens == (code ? 3 : 2));
  }
  REQUIRE(b_opens == 2);  // One metadata handle and one scan handle, even when A fails.
  REQUIRE(f.fs->live_handles == 0);
}

TEST_CASE("Iceberg reports the first unrecovered delete error in manifest order",
          "[parquet_delete_reader][iceberg][remote]")
{
  auto const code = GENERATE(ENOENT, EMFILE, ENFILE);
  CAPTURE(code);
  remote_scan f;
  auto& tasks = f.tasks();
  std::atomic<int> a_opens{0}, b_opens{0};
  f.fs->on_open = [&](auto const& file) {
    if (file == file_b && ++b_opens == 1) {
      tasks.watch_current();
      throw_io(EIO, "B failed");
    }
    if (file == file_a && ++a_opens == 1) {
      tasks.finished.wait("B did not fail first");
      throw_io(code, "A failed");
    }
  };
  // A precedes B. If A recovers, B's saved error must survive without reopening B.
  REQUIRE_THROWS_WITH(f.positions({file_a, file_b}),
                      Catch::Matchers::ContainsSubstring(code == ENOENT ? "A failed" : "B failed"));
  REQUIRE(a_opens == (code == ENOENT ? 1 : 3));
  REQUIRE(b_opens == 1);
  REQUIRE(f.fs->live_handles == 0);
}

TEST_CASE("Iceberg preserves delete file errors when a task fails to start",
          "[parquet_delete_reader][iceberg][remote]")
{
  auto const [fail_at, code, opens, message] = GENERATE(table<int, int, int, char const*>({
    {1, 0, 0, "task failed"},
    {2, EIO, 1, "file failed"},
    {2, EMFILE, 3, "task failed"},
  }));
  CAPTURE(fail_at, code);
  remote_scan f;
  std::atomic<int> starts{0}, a{0}, b{0};
  f.tasks().on_start = [&] {
    if (++starts >= fail_at) throw std::runtime_error("task failed");
  };
  f.fs->on_open = [&](auto const& file) {
    auto& count = file == file_a ? a : b;
    if (++count == 1) throw_io(code, "file failed");
  };
  REQUIRE_THROWS_WITH(f.positions({file_a, file_b}), Catch::Matchers::ContainsSubstring(message));
  REQUIRE(starts >= fail_at);
  REQUIRE((a == 0 || b == 0));  // A cancelled task never opens its file.
  REQUIRE(a + b == opens);
  REQUIRE(f.fs->live_handles == 0);
}

TEST_CASE("Iceberg fits position deletes into two open handles",
          "[parquet_delete_reader][iceberg][remote]")
{
  remote_scan f;
  f.set({"threads=4"});
  auto const limit = std::string(GENERATE("filesystem", "DuckDB", "Sirius"));
  CAPTURE(limit);
  if (limit == "DuckDB") f.set({"debug_file_descriptor_limit=8"});
  if (limit == "Sirius")
    duckdb::session_operator_params(*f.connection.context).iceberg_position_delete_max_files = 1;
  if (limit != "filesystem")
    f.tasks().on_start = [] { throw std::runtime_error("one-file batch scheduled tasks"); };

  test_event exhausted;
  f.fs->on_open = [&](auto const&) {
    if (f.fs->live_handles > 2) {
      if (limit != "filesystem") throw std::runtime_error("ignored one-file limit");
      exhausted.signal();
      throw_io(EMFILE, "out of handles");
    }
    if (limit == "filesystem") exhausted.wait("parallel opens never hit the handle limit");
  };
  REQUIRE(f.positions({file_a, file_b, file_c, file_d}) == std::vector<int64_t>{0, 0, 0, 0});
  REQUIRE(f.fs->live_handles == 0);
  REQUIRE(duckdb::ReadAheadOpenFile::Count() == 0);
}

TEST_CASE("Concurrent Iceberg scans share the open-file budget", "[parquet_delete_reader][remote]")
{
  using duckdb::ReadAheadOpenFile;
  REQUIRE(ReadAheadOpenFile::Count() == 0);
  remote_scan first, second;
  first.set({"debug_file_descriptor_limit=16"});
  second.set({"debug_file_descriptor_limit=16"});
  test_event started, release;
  first.tasks().on_start = [&] {
    started.signal();
    release.wait("second scan stalled");
  };
  // The first scan has reserved both slots. The second can make progress one file at a time.
  second.tasks().on_start = [] { throw std::runtime_error("second scan started parallel tasks"); };
  second.fs->on_open      = [](auto const&) {
    if (ReadAheadOpenFile::Count() != 3) throw std::runtime_error("unexpected slot count");
  };
  auto pending = std::async(std::launch::async, [&] { return first.positions({file_a, file_b}); });
  started.wait("first scan did not start");
  auto const reserved = ReadAheadOpenFile::Count();
  auto result         = second.positions({file_a, file_b});
  release.signal();
  REQUIRE(pending.get() == std::vector<int64_t>{0, 0});
  REQUIRE(result == std::vector<int64_t>{0, 0});
  REQUIRE(reserved == 2);
  REQUIRE((first.fs->live_handles == 0 && second.fs->live_handles == 0));
  REQUIRE(ReadAheadOpenFile::Count() == 0);
}

TEST_CASE("Iceberg retries native descriptor errors during Parquet prefetch",
          "[parquet_delete_reader][iceberg][remote]")
{
  remote_scan f(4096);
  f.set(
    {"threads=1", "async_threads=2", "read_ahead_depth=2", "disable_parquet_prefetching=false"});
  std::atomic<bool> failed{false};
  f.fs->on_read = [&](auto const&, int64_t count, duckdb::idx_t offset) {
    if (f.fs->is_data_read(count, offset) && !failed.exchange(true))
      throw std::system_error(EMFILE, std::system_category(), "prefetch");
  };
  auto positions = f.positions({file_a});
  REQUIRE(failed);
  REQUIRE(positions.size() == 4096);
  REQUIRE(f.fs->live_handles == 0);
}

TEST_CASE("An in-flight Parquet read error prevents a descriptor retry",
          "[parquet_delete_reader][iceberg][remote]")
{
  bool const prefetch = GENERATE(false, true);
  CAPTURE(prefetch);
  remote_scan f(4096);
  f.set({"threads=4",
         "async_threads=2",
         "read_ahead_depth=2",
         prefetch ? "disable_parquet_prefetching=false" : "disable_parquet_prefetching=true"});
  auto& tasks = f.tasks();
  std::atomic<int> opens{0}, reads{0};
  f.fs->on_open = [&](auto const& file) {
    if (file == file_a) ++opens;
  };
  f.fs->on_read = [&](auto const& file, int64_t count, duckdb::idx_t offset) {
    if (file != file_a || !f.fs->is_data_read(count, offset)) return;
    int n = ++reads;
    if (n == 1) {
      tasks.finished.wait("descriptor error not published");
      throw_io(EIO, "in-flight read failed");
    }
    if (n == 2) {
      tasks.watch_current();
      throw_io(EMFILE, "out of handles");
    }
  };
  REQUIRE_THROWS_WITH(f.positions({file_a, file_b}),
                      Catch::Matchers::ContainsSubstring("in-flight read failed"));
  REQUIRE(opens == 2);
  REQUIRE(f.fs->live_handles == 0);
}

TEST_CASE("Parquet delete prefetch preserves recovery after claiming a row group",
          "[parquet_delete_reader][remote]")
{
  auto const code       = GENERATE(EMFILE, ENFILE, EIO);
  auto const fail_group = GENERATE(0U, 1U);
  CAPTURE(code, fail_group);
  remote_scan f(4096);
  f.set({fail_group == 0 ? "threads=2" : "threads=1",
         "async_threads=2",
         "read_ahead_depth=3",
         "disable_parquet_prefetching=false"});
  REQUIRE_FALSE(f.connection.Query("CALL enable_logging('ReadAheadBudget')")->HasError());

  // Hold group 0 in verify until the other worker has pushed group 1 and tries to claim again.
  // To fail group 1, a single worker queues group 0 first, so reusing the default index 0 fails.
  test_event first_claimed, second_pushed;
  std::once_flag choose_first;
  std::thread::id first, second;
  std::atomic<unsigned> verifications{0};
  bool scanning = false;
  parquet_delete_read_options options;
  options.check_stop = [&] {
    if (!scanning || fail_group == 1) return;
    auto const self = std::this_thread::get_id();
    std::call_once(choose_first, [&] { first = self; });
    if (self == first) return;
    first_claimed.wait("group 0 was never claimed");
    // Async I/O also checks for stops, possibly before the job reaches the queue.
    if (self == second) second_pushed.signal();
  };
  options.verify_remote = [&](auto&) {
    if (!scanning) return;
    // A second failure during decode could hide a lost scheduling error.
    auto const group = verifications++;
    if (group > 1) throw std::logic_error("verification after scheduling failure");
    if (group != fail_group) {
      second = std::this_thread::get_id();
      return;
    }
    if (group == 0) {
      first_claimed.signal();
      second_pushed.wait("group 1 was never pushed");
    }
    throw_io(code, "I/O failure after claiming a group");
  };
  auto bind = [&](auto const& columns, uint64_t rows) {
    scanning = true;
    return position_projection(columns, rows);
  };
  std::atomic<bool> decoded{false};
  options.after_decode_for_testing = [&] { decoded = true; };
  try {
    f.read(options, bind, [](auto&) {});
    FAIL("Expected the original scheduling error");
  } catch (duckdb::IOException const& ex) {
    duckdb::ErrorData error(ex);
    REQUIRE(error.RawMessage() == "I/O failure after claiming a group");
    REQUIRE(error.ExtraInfo().at("errno") == std::to_string(code));
  }
  REQUIRE(verifications == 2);
  REQUIRE_FALSE(decoded);
  REQUIRE(f.fs->live_handles == 0);

  // EIO aborts the file. A recoverable exit must keep the queue contiguous
  // even if the peer happens to observe the failure before checking for gaps.
  auto jobs = f.connection.Query("SELECT * FROM duckdb_logs WHERE type = 'ReadAheadBudget'");
  REQUIRE_FALSE(jobs->HasError());
  REQUIRE(jobs->RowCount() == (code == EIO ? 1 : 2));
}

TEST_CASE("Parquet delete prefetch preserves the caller's interrupt",
          "[parquet_delete_reader][remote]")
{
  remote_scan f(4096);
  f.set(
    {"threads=1", "async_threads=2", "read_ahead_depth=2", "disable_parquet_prefetching=false"});
  static thread_local int task_depth = 0;
  f.tasks().on_start                 = [] { ++task_depth; };
  f.tasks().on_stop                  = [] { --task_depth; };
  parquet_delete_read_options options;
  options.check_stop = [&] {
    if (task_depth > 0) throw duckdb::InterruptException();
  };
  REQUIRE_THROWS_AS(f.read(options, position_projection, [](auto&) {}), duckdb::InterruptException);
  REQUIRE(f.fs->live_handles == 0);
}

TEST_CASE("Parquet delete allocation and OOM regressions", "[parquet_delete_reader][iceberg]")
{
  delete_fixture f;
#if SIRIUS_DELETE_ALLOC_PRELOAD
  using fault = sirius::test::scoped_host_allocation_fault;
  if (!fault::available()) {
    auto const exe = std::filesystem::read_symlink("/proc/self/exe");
    auto const helper =
      exe.parent_path().parent_path().parent_path() / "libsirius_host_allocation_fault.so";
    REQUIRE(std::filesystem::is_regular_file(helper));
    std::string preload = helper.string();
    if (auto const* prior = std::getenv("LD_PRELOAD"); prior && *prior)
      preload += std::string(":") + prior;
    if (sirius::test::run_isolated({},
                                   {{"LD_PRELOAD", preload},
                                    {"SIRIUS_REGISTRY_PRELOAD_CHILD", "1"},
                                    {"SIRIUS_TEST_LOG_DIR", f.directory.string()}}))
      return;
    REQUIRE(fault::available());
  }
#endif
  f.set({"threads=1"});
  SECTION("an allocation failure during error classification must propagate")
  {
    f.write(1);
#if SIRIUS_DELETE_ALLOC_PRELOAD
    // Construct the exception before arming so only classification is under test.
    std::optional<fault> oom_fault;
    auto read_with_fault = [&](std::exception_ptr const& cause) {
      oom_fault.reset();
      try {
        f.read({}, position_projection, [&](duckdb::DataChunk&) {
          oom_fault.emplace(fault::every_allocation_scope, 1);
          std::rethrow_exception(cause);
        });
      } catch (...) {
        // Disarm before Catch2 can allocate while checking the result.
        if (oom_fault) (void)oom_fault->stop();
        throw;
      }
    };

    REQUIRE_THROWS_AS(read_with_fault(std::make_exception_ptr(std::bad_alloc{})), std::bad_alloc);
    REQUIRE((oom_fault && oom_fault->stop() == 0 && !oom_fault->fired()));

    for (int code : {EMFILE, ENFILE, EIO}) {
      auto const io_error = std::make_exception_ptr(
        duckdb::IOException({{"errno", std::to_string(code)}}, "preconstructed DuckDB IO error"));
      REQUIRE_THROWS_AS(read_with_fault(io_error), std::bad_alloc);
      REQUIRE((oom_fault && oom_fault->fired()));
    }
#else
    REQUIRE_THROWS_AS(f.read({}, position_projection, [](auto&) { throw std::bad_alloc(); }),
                      std::bad_alloc);
#endif
  }

  constexpr std::size_t large_count = 262144;
  auto check_large_allocation       = []([[maybe_unused]] bool expected, auto&& fn) {
#if SIRIUS_DELETE_ALLOC_PRELOAD
    fault obs(fault::every_allocation_scope, 0);
    fn();
    (void)obs.stop();
    REQUIRE((obs.largest() >= large_count * sizeof(int64_t)) == expected);
#else
    fn();
#endif
  };

  SECTION("only a merge needs a second positions buffer")
  {
    for (std::size_t n : {1, 2}) {
      CAPTURE(n);
      std::vector<position_delete_run> runs;
      for (std::size_t i = 0; i < n; ++i)
        runs.push_back({i, "data.parquet", std::vector<int64_t>(large_count / n)});
      auto const* data = runs.front().positions.data();
      std::unordered_map<std::string, std::vector<int64_t>> positions;
      check_large_allocation(n == 2,
                             [&] { append_position_delete_runs(std::move(runs), positions); });
      REQUIRE(positions.at("data.parquet").size() == large_count);
      if (n == 1) REQUIRE(positions.at("data.parquet").data() == data);
    }
  }

  SECTION("rows for inactive paths are validated and discarded during decoding")
  {
    f.write_sql(f.path,
                "SELECT 'inactive.parquet' AS file_path, i::BIGINT AS pos FROM range(262144) t(i) "
                "UNION ALL SELECT 'active.parquet', i::BIGINT FROM range(16) t(i)",
                large_count + 16);
    iceberg_delete_discovery filtered{
      .positional_delete_files = {f.path},
      .position_order =
        position_delete_order{
          .delete_files = {1}, .delete_partitions = {0}, .data_files = {{"active.parquet", 0}}},
    };
    std::shared_ptr<IcebergDeleteData const> filtered_result, all;
    check_large_allocation(false, [&] { filtered_result = f.load(filtered); });
    check_large_allocation(true, [&] { all = f.load({.positional_delete_files = {f.path}}); });
    REQUIRE(all->positional_deletes.at("inactive.parquet").size() == large_count);
    REQUIRE(filtered_result->positional_deletes.size() == 1);
    std::vector<int64_t> expected(16);
    std::iota(expected.begin(), expected.end(), 0);
    REQUIRE(filtered_result->positional_deletes.at("active.parquet") == expected);

    std::filesystem::remove(f.path);
    f.write_sql(f.path,
                "SELECT 'inactive.parquet' AS file_path, CAST(NULL AS BIGINT) AS pos "
                "UNION ALL SELECT 'active.parquet', 1::BIGINT");
    REQUIRE_THROWS_WITH(f.load(filtered),
                        Catch::Matchers::ContainsSubstring("Invalid null position delete"));
  }
}

TEST_CASE("Remote Parquet deletes reject replacement and release handles on failure",
          "[parquet_delete_reader][remote]")
{
  delete_fixture f;
  REQUIRE_FALSE(f.connection.Query("SET threads=1")->HasError());
  f.write(10000);
  auto fs                 = duckdb::make_uniq<delete_remote_fs>(f.path);
  auto& remote            = *fs;
  remote.expected_context = f.connection.context.get();
  f.db.GetFileSystem().RegisterSubSystem(std::move(fs));
  f.path = "delete-remote://bucket/deletes.parquet";
  SECTION("replacement between footer and scan")
  {
    REQUIRE_THROWS_WITH(f.read(
                          {},
                          [&](auto const&, uint64_t) {
                            ++remote.generation;
                            return std::vector<uint64_t>{0};
                          },
                          [](auto&) {}),
                        Catch::Matchers::ContainsSubstring("object changed"));
  }
  SECTION("bound trailer is read from the current object even when the file cache is warm")
  {
    // The custom scheme needs local-file caching to exercise DuckDB's external cache.
    REQUIRE_FALSE(f.connection.Query("SET cache_local_files=true")->HasError());
    REQUIRE_FALSE(f.connection.Query("SET enable_external_file_cache=true")->HasError());
    remote.versioned     = false;
    remote.last_modified = duckdb::timestamp_t(1000000);
    auto offset          = remote.bytes.size() - 8;
    parquet_delete_read_options options;
    bool bound = GENERATE(true, false);
    if (bound) {
      options.expected_footer_size =
        duckdb::Load<uint32_t>(duckdb::const_data_ptr_cast(remote.bytes.data() + offset));
    } else {
      options.verify_unbound_trailer = true;
    }
    f.read(options, position_projection, [](auto&) {});

    // Replace the trailer while retaining the size and modification time.
    ++remote.generation;
    remote.bytes.back() ^= 1;
    REQUIRE_THROWS_WITH(f.read(options, position_projection, [](auto&) {}),
                        Catch::Matchers::ContainsSubstring("footer differs from binding"));
  }
  SECTION("replacement during batches")
  {
    REQUIRE_FALSE(f.connection.Query("SET read_ahead_depth=1")->HasError());
    REQUIRE_THROWS(f.read({}, position_projection, [&](auto&) { ++remote.generation; }));
  }
  SECTION("additional bound identity rejects before publishing")
  {
    parquet_delete_read_options options;
    options.verify_remote = [](auto&) { throw std::runtime_error("bound identity mismatch"); };
    REQUIRE_THROWS_WITH(
      f.read(options, position_projection, [](auto&) { FAIL("must not publish"); }),
      "bound identity mismatch");
  }
  SECTION("cancellation between remote batches")
  {
    std::atomic<bool> stop{false};
    parquet_delete_read_options options;
    options.check_stop = [&] {
      if (stop) throw std::runtime_error("cancelled");
    };
    REQUIRE_THROWS_WITH(f.read(options, position_projection, [&](auto&) { stop = true; }),
                        "cancelled");
  }
  REQUIRE(remote.live_handles == 0);
}

TEST_CASE("HTTP Parquet position deletes match SQL read_parquet", "[.][parquet_delete_http]")
{
  auto root      = std::getenv("SIRIUS_DELETE_HTTP_ROOT");
  auto url       = std::getenv("SIRIUS_DELETE_HTTP_URL");
  auto extension = std::getenv("SIRIUS_DELETE_HTTPFS");
  REQUIRE(root);
  REQUIRE(url);
  REQUIRE(extension);
  delete_fixture f;
  f.write(10000);
  auto loaded =
    f.connection.Query("LOAD '" + duckdb::StringUtil::Replace(extension, "'", "''") + "'");
  INFO((loaded->HasError() ? loaded->GetError() : "loaded"));
  REQUIRE_FALSE(loaded->HasError());
  std::filesystem::copy_file(f.path,
                             std::filesystem::path(root) / "deletes.parquet",
                             std::filesystem::copy_options::overwrite_existing);
  REQUIRE_FALSE(f.connection.Query("SET enable_external_file_cache=false")->HasError());
  f.path = url;
  f.connection.BeginTransaction();
  auto baseline = f.connection.Query("SELECT count(*), sum(pos) FROM read_parquet('" +
                                     duckdb::StringUtil::Replace(f.path, "'", "''") + "')");
  INFO((baseline->HasError() ? baseline->GetError() : "queried"));
  REQUIRE_FALSE(baseline->HasError());
  auto expected = baseline->Fetch();
  REQUIRE(expected);
  REQUIRE(expected->GetValue(0, 0).GetValue<int64_t>() == 10000);
  auto io = sirius::test::make_test_local_ioctx();
  iceberg_delete_discovery discovery;
  discovery.positional_delete_files.push_back(f.path);
  auto result           = load_delete_payload(*f.connection.context, "remote-table", io, discovery);
  auto const& positions = result->positional_deletes.at("data.parquet");
  REQUIRE(positions.size() == 10000);
  int64_t sum = 0;
  for (auto position : positions)
    sum += position;
  REQUIRE(sum == expected->GetValue(1, 0).GetValue<int64_t>());
  f.connection.Commit();
}

TEST_CASE("S3 Parquet position deletes match SQL and enforce credentials", "[.][parquet_delete_s3]")
{
  if (!sirius::test::ensure_s3_test_env()) SKIP("S3 test backend is not enabled");
  auto env = [](char const* name) {
    auto value = std::getenv(name);
    REQUIRE(value);
    return std::string(value);
  };
  auto quote = [](std::string const& value) {
    return "'" + duckdb::StringUtil::Replace(value, "'", "''") + "'";
  };
  delete_fixture f;
  f.write(10000);
  std::ifstream input(f.path, std::ios::binary);
  std::vector<uint8_t> bytes(std::istreambuf_iterator<char>{input}, {});
  auto key = "parquet-delete-reader/positions.parquet";
  if (!sirius::test::put_s3_test_object(key, bytes))
    SKIP("This test uploads fixtures only to the managed local S3 backend");

  // This comparison targets DuckDB HTTPFS. The standard test host also
  // registers SiriusHttpFS, whose precedence and admission are tested separately.
  auto& files = f.db.GetFileSystem();
  for (auto const& name : files.ListSubSystems()) {
    if (name == "SiriusHttpFS") files.UnregisterSubSystem(name);
  }
  auto loaded = f.connection.Query("LOAD httpfs");
  INFO((loaded->HasError() ? loaded->GetError() : "httpfs loaded"));
  REQUIRE_FALSE(loaded->HasError());
  REQUIRE_FALSE(f.connection.Query("SET enable_external_file_cache=false")->HasError());
  auto endpoint = env("SIRIUS_TEST_S3_ENDPOINT");
  REQUIRE(endpoint.starts_with("http://"));
  endpoint.erase(0, 7);
  auto bucket    = env("SIRIUS_TEST_S3_BUCKET");
  auto uri       = "s3://" + bucket + "/" + key;
  auto configure = [&](std::string const& secret) {
    auto result = f.connection.Query(
      "CREATE OR REPLACE SECRET delete_reader_s3 (TYPE S3, KEY_ID " +
      quote(env("SIRIUS_TEST_S3_ACCESS_KEY")) + ", SECRET " + quote(secret) + ", REGION " +
      quote(env("SIRIUS_TEST_S3_REGION")) + ", ENDPOINT " + quote(endpoint) +
      ", URL_STYLE 'path', USE_SSL false, SCOPE " + quote("s3://" + bucket) + ")");
    REQUIRE_FALSE(result->HasError());
  };
  auto credential = env("SIRIUS_TEST_S3_SECRET_KEY");
  configure(credential);
  f.connection.BeginTransaction();
  auto baseline =
    f.connection.Query("SELECT count(*), sum(pos) FROM read_parquet(" + quote(uri) + ")");
  INFO((baseline->HasError() ? baseline->GetError() : "SQL baseline read"));
  REQUIRE_FALSE(baseline->HasError());
  auto expected = baseline->Fetch();
  REQUIRE(expected);
  REQUIRE(expected->GetValue(0, 0).GetValue<int64_t>() == 10000);
  auto expected_sum = expected->GetValue(1, 0).GetValue<int64_t>();

  auto io = sirius::test::make_test_local_ioctx();
  iceberg_delete_discovery discovery;
  discovery.positional_delete_files.push_back(uri);
  auto read = [&] { return load_delete_payload(*f.connection.context, "s3-table", io, discovery); };
  auto result           = read();
  auto const& positions = result->positional_deletes.at("data.parquet");
  REQUIRE(positions.size() == 10000);
  int64_t sum = 0;
  for (auto position : positions)
    sum += position;
  REQUIRE(sum == expected_sum);
  f.connection.Commit();

  // Reusing the same URI must not bypass authentication via warmed caches.
  configure("intentionally-invalid-test-secret");
  f.connection.BeginTransaction();
  REQUIRE_THROWS(read());
  f.connection.Rollback();

  configure(credential);
  f.connection.BeginTransaction();
  REQUIRE(read()->positional_deletes.at("data.parquet").size() == 10000);
  f.connection.Commit();

  // Secrets are database-wide. Use session settings for two distinct identities
  // sharing one database, URL and external file cache.
  REQUIRE_FALSE(f.connection.Query("DROP SECRET delete_reader_s3")->HasError());
  REQUIRE_FALSE(f.connection.Query("SET enable_external_file_cache=true")->HasError());
  duckdb::Connection good(f.db), bad(f.db);
  auto configure_session = [&](duckdb::Connection& con, std::string const& secret) {
    for (auto const& [name, value] : std::vector<std::pair<std::string, std::string>>{
           {"s3_access_key_id", env("SIRIUS_TEST_S3_ACCESS_KEY")},
           {"s3_secret_access_key", secret},
           {"s3_region", env("SIRIUS_TEST_S3_REGION")},
           {"s3_endpoint", endpoint},
           {"s3_url_style", "path"}}) {
      REQUIRE_FALSE(con.Query("SET " + name + "=" + quote(value))->HasError());
    }
    REQUIRE_FALSE(con.Query("SET s3_use_ssl=false")->HasError());
    REQUIRE_FALSE(con.Query("SET http_retries=0")->HasError());
  };
  configure_session(good, credential);
  configure_session(bad, "intentionally-invalid-test-secret");
  auto read_connection = [&](duckdb::Connection& con) {
    return load_delete_payload(*con.context, "s3-table", io, discovery);
  };
  good.BeginTransaction();
  auto warmed = read_connection(good);
  good.Commit();
  auto cached = f.connection.Query(
    "SELECT count(*) FROM duckdb_external_file_cache() WHERE path=" + quote(uri) + " AND loaded");
  REQUIRE_FALSE(cached->HasError());
  REQUIRE(cached->Fetch()->GetValue(0, 0).GetValue<int64_t>() > 0);

  std::barrier start(2);
  using outcome = std::pair<std::shared_ptr<const IcebergDeleteData>, std::string>;
  auto exercise = [&](duckdb::Connection& con) {
    std::vector<outcome> outcomes;
    for (int round = 0; round < 4; ++round) {
      start.arrive_and_wait();
      try {
        con.BeginTransaction();
        auto data = read_connection(con);
        con.Commit();
        outcomes.emplace_back(std::move(data), "");
      } catch (std::exception const& error) {
        outcomes.emplace_back(nullptr, error.what());
        con.Query("ROLLBACK");
      }
    }
    return outcomes;
  };
  auto valid          = std::async(std::launch::async, exercise, std::ref(good));
  auto denied         = std::async(std::launch::async, exercise, std::ref(bad));
  auto valid_results  = valid.get();
  auto denied_results = denied.get();
  for (auto const& [data, error] : valid_results) {
    INFO(error);
    REQUIRE(data);
    REQUIRE(data->positional_deletes == warmed->positional_deletes);
  }
  for (auto const& [data, error] : denied_results) {
    INFO(error);
    REQUIRE_FALSE(data);
    REQUIRE(error.find("403") != std::string::npos);
  }
  configure_session(bad, credential);
  bad.BeginTransaction();
  REQUIRE(read_connection(bad)->positional_deletes == warmed->positional_deletes);
  bad.Commit();
}
