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
#include <duckdb/common/file_opener.hpp>
#include <duckdb/common/file_system.hpp>
#include <duckdb/main/client_context.hpp>
#include <duckdb/main/client_context_state.hpp>
#include <duckdb/main/prepared_statement.hpp>
#include <duckdb/parallel/scan_read_ahead.hpp>
#include <duckdb/storage/external_file_cache/caching_file_system.hpp>
#include <op/scan/iceberg_metadata_reader.hpp>
#include <op/scan/parquet_delete_reader.hpp>
#include <parquet_extension.hpp>
#include <parquet_reader.hpp>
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
#include <fcntl.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utils/child_process_environment.hpp>
#include <utils/host_allocation_fault.hpp>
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
#include <map>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <stdexcept>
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
  auto load(iceberg_delete_discovery const& discovery, char const* table = "remote-table")
  {
    auto io = sirius::test::make_test_local_ioctx();
    return load_delete_payload(*connection.context, table, io, discovery);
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
      *connection.context, duckdb::OpenFileInfo(path), options, bind, [&] { return consume; });
  }
  void read(parquet_delete_read_options const& options,
            parquet_delete_bind const& bind,
            std::function<void(duckdb::DataChunk&)> const& consume)
  {
    read(options, bind, [&](duckdb::DataChunk& chunk, uint64_t) { consume(chunk); });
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
  f.write(10000);
  uint64_t count = 0, batches = 0;
  f.read(
    {},
    [](auto const& columns, uint64_t rows) {
      REQUIRE(rows == 10000);
      REQUIRE(columns[0].name == "pos");
      REQUIRE(columns[0].type == duckdb::LogicalType::BIGINT);
      return std::vector<uint64_t>{1, 0, 2};
    },
    [&](duckdb::DataChunk& chunk, uint64_t row_group) {
      ++batches;
      REQUIRE(chunk.ColumnCount() == 3);
      for (duckdb::idx_t i = 0; i < chunk.size(); ++i) {
        REQUIRE(chunk.GetValue(0, i).GetValue<std::string>() == "data.parquet");
        REQUIRE(chunk.GetValue(1, i).GetValue<int64_t>() == int64_t(count));
        // The fixture writes row groups of 2048 rows.
        REQUIRE(row_group == count / 2048);
        REQUIRE(chunk.GetValue(2, i).GetValue<int64_t>() == int64_t(count % 3));
        ++count;
      }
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
      *f.connection.context, duckdb::OpenFileInfo(f.path), options, position_projection, [&] {
        auto worker = workers++;
        REQUIRE(worker < 2);
        return [&, worker](duckdb::DataChunk& chunk, uint64_t row_group) {
          if (fail) {
            ++consumed;
            throw std::runtime_error("consumer failed");
          }
          if (positions[worker].empty()) consumers.wait_for_peer();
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

TEST_CASE("Parquet deletes reserve footer rows across workers before consuming",
          "[parquet_delete_reader]")
{
  delete_fixture f;
  REQUIRE_FALSE(f.connection.Query("SET threads=2")->HasError());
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
  worker_rendezvous rendezvous;
  parquet_delete_read_options options;
  options.after_decode_for_testing = [&] { rendezvous.wait_for_peer(); };
  std::atomic<uint64_t> consumed{0};
  REQUIRE_THROWS_WITH(
    f.read(options, position_projection, [&](auto& chunk) { consumed += chunk.size(); }),
    Catch::Matchers::ContainsSubstring("exceed footer count"));
  REQUIRE(consumed <= 2048);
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

  std::filesystem::remove(f.path);
  f.write_sql(
    f.path, "SELECT 'data.parquet' AS file_path, (9999 - i)::BIGINT AS pos FROM range(10000) t(i)");
  result = load_delete_payload(*f.connection.context, "test-table", io, discovery);
  REQUIRE(result->positional_deletes.at("data.parquet") == ascending);
  REQUIRE(result->position_sets_sorted == 1);

  std::filesystem::remove(f.path);
  f.write_sql(f.path,
              "SELECT 'data.parquet' AS file_path, v::BIGINT AS pos "
              "FROM (VALUES (5), (-1), (5), (2)) t(v)");
  result = load_delete_payload(*f.connection.context, "test-table", io, discovery);
  REQUIRE(result->positional_deletes.at("data.parquet") == std::vector<int64_t>{-1, 2, 5, 5});
  REQUIRE(result->position_sets_sorted == 1);

  std::filesystem::remove(f.path);
  f.write(10000);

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

  for (auto expression : {"NULL::BIGINT", "'bad'::VARCHAR"}) {
    std::filesystem::remove(f.path);
    f.write_sql(f.path,
                "SELECT 'data.parquet' AS file_path, " + std::string(expression) + " AS pos");
    REQUIRE_THROWS(load_delete_payload(*f.connection.context, "test-table", io, discovery));
  }
}

TEST_CASE("Iceberg position-delete runs preserve row-group order and reuse alternating runs",
          "[parquet_delete_reader][iceberg]")
{
  std::vector<position_delete_run> runs;
  runs.push_back({3, "b.parquet", {40, 41}});
  runs.push_back({0, "a.parquet", {0, 1}});
  runs.push_back({2, "a.parquet", {6}});
  runs.push_back({2, "b.parquet", {7, 9}});
  runs.push_back({1, "a.parquet", {2, 5}});
  std::unordered_map<std::string, std::vector<int64_t>> positions{{"a.parquet", {-3}}};
  append_position_delete_runs(std::move(runs), positions);
  REQUIRE(positions.at("a.parquet") == std::vector<int64_t>{-3, 0, 1, 2, 5, 6});
  REQUIRE(positions.at("b.parquet") == std::vector<int64_t>{7, 9, 40, 41});

  position_delete_run_builder worker;
  worker.positions_of(0, "a.parquet").push_back(1);
  worker.positions_of(0, "b.parquet").push_back(2);
  worker.positions_of(0, "a.parquet").push_back(3);
  worker.positions_of(1, "a.parquet").push_back(4);
  REQUIRE(worker.runs.size() == 3);
  REQUIRE(worker.runs[0].positions == std::vector<int64_t>{1, 3});
  REQUIRE(worker.runs[2].row_group == 1);
  REQUIRE(worker.runs[2].positions == std::vector<int64_t>{4});

  append_position_delete_runs({{0, "empty.parquet", {}}}, positions);
  REQUIRE_FALSE(positions.contains("empty.parquet"));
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
    ~remote_handle() override
    {
      --owner.live_handles;
      if (owner.on_close) owner.on_close();
    }
    void Close() override {}
    delete_remote_fs& owner;
    uint64_t generation;
  };
  std::function<void(std::string const&)> before_open;
  std::function<void()> before_read;
  std::function<void(std::string const&, int64_t, duckdb::idx_t)> on_read;
  std::function<void(std::string const&)> after_read;
  std::function<void()> on_close;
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
    if (before_open) before_open(path);
    return duckdb::make_uniq<remote_handle>(*this, path, flags);
  }
  void Read(duckdb::FileHandle& h, void* buffer, int64_t count, duckdb::idx_t offset) override
  {
    if (before_read) before_read();
    if (on_read) on_read(h.path, count, offset);
    auto& handle = static_cast<remote_handle&>(h);
    if (handle.generation != generation) throw duckdb::IOException("Remote precondition failed");
    if (count < 0 || offset > bytes.size() || uint64_t(count) > bytes.size() - offset)
      throw duckdb::IOException("Remote short read");
    std::memcpy(buffer, bytes.data() + offset, count);
    if (after_read) after_read(h.path);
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
  remote.before_read      = [&] {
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

namespace {
struct scoped_task_hook {
  struct state_t final : duckdb::ClientContextState {
    std::function<void()> on_start, on_stop;
    void OnTaskStart(duckdb::ClientContext&) override
    {
      if (on_start) on_start();
    }
    void OnTaskStop(duckdb::ClientContext&) override
    {
      if (on_stop) on_stop();
    }
  };
  duckdb::ClientContext& context;
  std::string key;
  scoped_task_hook(duckdb::ClientContext& ctx,
                   std::string key_p,
                   std::function<void()> on_start,
                   std::function<void()> on_stop)
    : context(ctx), key(std::move(key_p))
  {
    auto s      = duckdb::make_shared_ptr<state_t>();
    s->on_start = std::move(on_start);
    s->on_stop  = std::move(on_stop);
    context.registered_state->Insert(key, std::move(s));
  }
  ~scoped_task_hook() { context.registered_state->Remove(key); }
};

struct test_gate {
  std::mutex mutex;
  std::condition_variable cv;
  int remaining;
  bool timed_out = false;
  explicit test_gate(int count = 1) : remaining(count) {}
  void arrive()
  {
    std::lock_guard lock(mutex);
    if (remaining > 0 && --remaining == 0) cv.notify_all();
  }
  bool wait(char const* timeout_error = nullptr)
  {
    std::unique_lock lock(mutex);
    if (cv.wait_for(lock, std::chrono::seconds(5), [&] { return remaining == 0; })) return true;
    timed_out = true;
    if (timeout_error) throw duckdb::IOException(timeout_error);
    return false;
  }
};

struct task_settle_latch {
  std::mutex mutex;
  std::optional<std::thread::id> thread;
  test_gate gate;
  bool settled = false;
  void arm()
  {
    std::lock_guard lock(mutex);
    thread = std::this_thread::get_id();
  }
  void on_stop()
  {
    bool match = false;
    {
      std::lock_guard lock(mutex);
      match = thread && std::this_thread::get_id() == *thread;
      if (match) settled = true;
    }
    if (match) gate.arrive();
  }
  bool wait(char const* timeout_error = nullptr) { return gate.wait(timeout_error); }
  bool timed_out() const { return gate.timed_out; }
};

struct remote_fs_scope {
  delete_remote_fs& fs;
  ~remote_fs_scope()
  {
    fs.before_open = {};
    fs.before_read = {};
    fs.on_read     = {};
    fs.after_read  = {};
    fs.on_close    = {};
  }
  delete_remote_fs* operator->() { return &fs; }
};

remote_fs_scope attach_remote_fs(delete_fixture& f)
{
  auto fs              = duckdb::make_uniq<delete_remote_fs>(f.path);
  auto& ref            = *fs;
  ref.expected_context = f.connection.context.get();
  f.db.GetFileSystem().RegisterSubSystem(std::move(fs));
  return {ref};
}

[[noreturn]] void throw_errno(int err, std::string const& message)
{
  throw duckdb::IOException({{"errno", std::to_string(err)}}, "%s", message);
}

iceberg_delete_discovery remote_discovery(std::initializer_list<char const*> names)
{
  iceberg_delete_discovery discovery;
  for (auto const* name : names)
    discovery.positional_delete_files.push_back(std::string("delete-remote://bucket/") + name);
  return discovery;
}

#if SIRIUS_DELETE_ALLOC_PRELOAD
bool run_with_host_allocation_helper(std::string const& test_name,
                                     std::filesystem::path const& log_dir)
{
  if (sirius::test::scoped_host_allocation_fault::available()) return false;
  REQUIRE(std::getenv("SIRIUS_DELETE_ALLOC_CHILD") == nullptr);
  auto const exe = std::filesystem::read_symlink("/proc/self/exe");
  auto const helper =
    exe.parent_path().parent_path().parent_path() / "libsirius_host_allocation_fault.so";
  REQUIRE(std::filesystem::is_regular_file(helper));
  std::string preload = helper.string();
  if (auto const* prior = std::getenv("LD_PRELOAD"); prior && *prior)
    preload += std::string(":") + prior;
  sirius::test::child_process_environment env{{{"LD_PRELOAD", std::move(preload)},
                                               {"SIRIUS_REGISTRY_PRELOAD_CHILD", "1"},
                                               {"SIRIUS_DELETE_ALLOC_CHILD", "1"},
                                               {"SIRIUS_TEST_LOG_DIR", log_dir.string()}}};
  auto const out_path = log_dir / "child.log";
  auto const fd       = ::open(out_path.c_str(), O_CREAT | O_TRUNC | O_WRONLY, 0600);
  REQUIRE(fd >= 0);
  std::string exe_s = exe.string(), name = test_name, flag = "--reporter", rep = "compact";
  char* argv[] = {exe_s.data(), name.data(), flag.data(), rep.data(), nullptr};
  posix_spawn_file_actions_t actions;
  REQUIRE(::posix_spawn_file_actions_init(&actions) == 0);
  REQUIRE(::posix_spawn_file_actions_adddup2(&actions, fd, STDOUT_FILENO) == 0);
  REQUIRE(::posix_spawn_file_actions_adddup2(&actions, fd, STDERR_FILENO) == 0);
  REQUIRE(::posix_spawn_file_actions_addclose(&actions, fd) == 0);
  pid_t pid{};
  auto const rc = ::posix_spawn(&pid, exe_s.c_str(), &actions, nullptr, argv, env.data());
  ::posix_spawn_file_actions_destroy(&actions);
  ::close(fd);
  REQUIRE(rc == 0);
  int status = 0;
  pid_t waited{};
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
  while ((waited = ::waitpid(pid, &status, WNOHANG)) == 0 &&
         std::chrono::steady_clock::now() < deadline)
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  if (waited == 0) {
    ::kill(pid, SIGKILL);
    ::waitpid(pid, &status, 0);
    FAIL("allocation regression child timed out");
  }
  std::ifstream input(out_path);
  std::string output((std::istreambuf_iterator<char>(input)), {});
  INFO(output);
  REQUIRE(waited == pid);
  REQUIRE(WIFEXITED(status));
  REQUIRE(WEXITSTATUS(status) == 0);
  return true;
}
#endif
}  // namespace

TEST_CASE("Iceberg position-delete files of one scan are read at the same time",
          "[parquet_delete_reader][iceberg][remote]")
{
  delete_fixture f;
  f.set({"threads=4"});
  f.write(1000);
  std::mutex mutex;
  std::condition_variable cv;
  std::map<std::string, int> readers;
  std::size_t most = 0;
  bool gave_up     = false;
  auto remote      = attach_remote_fs(f);
  remote->on_read  = [&](std::string const& path, int64_t, duckdb::idx_t) {
    std::unique_lock lock(mutex);
    ++readers[path];
    most = std::max(most, readers.size());
    cv.notify_all();
    if (!gave_up && !cv.wait_for(lock, std::chrono::seconds(5), [&] { return most >= 2; }))
      gave_up = true;
  };
  remote->after_read = [&](std::string const& path) {
    std::lock_guard lock(mutex);
    if (--readers[path] == 0) readers.erase(path);
  };
  auto result = f.load(remote_discovery({"a.parquet", "b.parquet", "c.parquet", "d.parquet"}));
  REQUIRE(most >= 2);
  REQUIRE(result->positional_deletes.at("data.parquet").size() == 4000);
  REQUIRE(remote->live_handles == 0);
}

TEST_CASE("A failing Iceberg position-delete file stops the files listed after it",
          "[parquet_delete_reader][iceberg][remote]")
{
  delete_fixture f;
  f.set({"threads=2", "enable_external_file_cache=false"});
  f.write(200000);
  std::atomic<std::size_t> reads{0};
  std::atomic<bool> armed{false};
  test_gate sibling_started;
  task_settle_latch first_latch;
  auto remote         = attach_remote_fs(f);
  remote->before_open = [&](std::string const& path) {
    if (!armed || !path.ends_with("first.parquet")) return;
    sibling_started.wait("sibling file never started reading");
    first_latch.arm();
    throw duckdb::IOException("first file is missing");
  };
  remote->on_read = [&](std::string const&, int64_t, duckdb::idx_t) {
    auto const n = ++reads;
    if (!armed) return;
    if (n == 1) sibling_started.arrive();
    if (n > 1) first_latch.wait();
  };
  f.load(remote_discovery({"whole.parquet"}));
  auto const whole_file_reads = reads.load();
  REQUIRE(whole_file_reads > 20);

  reads = 0;
  armed = true;
  scoped_task_hook hook(*f.connection.context, "stop-probe", {}, [&] { first_latch.on_stop(); });
  REQUIRE_THROWS_WITH(f.load(remote_discovery({"first.parquet", "second.parquet"})),
                      Catch::Matchers::ContainsSubstring("first file is missing"));
  REQUIRE_FALSE(sibling_started.timed_out);
  REQUIRE_FALSE(first_latch.timed_out());
  REQUIRE(reads >= 1);
  REQUIRE(reads < whole_file_reads / 2);
  REQUIRE(remote->live_handles == 0);
}

TEST_CASE("Iceberg position-delete files merge and fail as a one-by-one read would",
          "[parquet_delete_reader][iceberg]")
{
  delete_fixture f;
  f.set({"threads=4"});
  auto write = [&](std::string const& name, std::string const& select) {
    return f.write_sql((f.directory / name).string(), select);
  };
  iceberg_delete_discovery discovery;

  SECTION("more files than one window, several per data file, listed out of position order")
  {
    std::unordered_map<std::string, std::vector<int64_t>> expected;
    for (int n = 0; n < 40; ++n) {
      auto const k    = (n * 17) % 40;
      auto const data = "data-" + std::to_string(k % 7) + ".parquet";
      discovery.positional_delete_files.push_back(
        write("d" + std::to_string(k) + ".parquet",
              "SELECT '" + data + "' AS file_path, (" + std::to_string(k * 10) +
                " + i)::BIGINT AS pos FROM range(10) t(i)"));
      for (int i = 0; i < 10; ++i)
        expected[data].push_back(k * 10 + i);
    }
    for (auto& [data, positions] : expected)
      std::sort(positions.begin(), positions.end());
    REQUIRE(f.load(discovery, "test-table")->positional_deletes == expected);
  }

  SECTION("sequence and partition filtering applies per delete file across windows")
  {
    f.set({"threads=2"});
    auto rows = [&](std::string const& name, std::string const& values) {
      return write(name,
                   "SELECT p AS file_path, v::BIGINT AS pos FROM (VALUES " + values + ") t(p, v)");
    };
    discovery.positional_delete_files = {
      rows("o0.parquet", "('data-a.parquet', 100), ('data-b.parquet', 200)"),
      rows("o1.parquet", "('data-a.parquet', 1), ('data-a.parquet', 2), ('data-b.parquet', 201)"),
      rows("o2.parquet", "('data-a.parquet', 3), ('data-a.parquet', 4)"),
      rows("o3.parquet", "('data-a.parquet', 101)"),
      rows("o4.parquet", "('data-b.parquet', 10), ('data-b.parquet', 11), ('data-a.parquet', 102)"),
      rows("o5.parquet", "('data-b.parquet', 103)"),
    };
    discovery.position_order = position_delete_order{
      .delete_files      = {4, 5, 6, 3, 2, 1},
      .newer_data_files  = {{"data-a.parquet", 5}, {"data-b.parquet", 2}},
      .delete_partitions = {1, 1, 1, 1, 2, 2},
      .data_files        = {{"data-a.parquet", 1}, {"data-b.parquet", 2}},
    };
    auto concurrent = f.load(discovery, "test-table");
    std::unordered_map<std::string, std::vector<int64_t>> const expected{
      {"data-a.parquet", {1, 2, 3, 4}},
      {"data-b.parquet", {10, 11}},
    };
    REQUIRE(concurrent->positional_deletes == expected);
    f.set({"threads=1"});
    REQUIRE(concurrent->positional_deletes == f.load(discovery, "test-table")->positional_deletes);
  }

  SECTION("the first failing file in list order is the one reported")
  {
    f.write(100);
    task_settle_latch second_latch;
    std::atomic<bool> first_failed{false}, second_failed{false};
    auto remote         = attach_remote_fs(f);
    remote->before_open = [&](std::string const& path) {
      if (path.ends_with("second-bad.parquet")) {
        second_failed = true;
        second_latch.arm();
        throw duckdb::IOException("second bad file");
      }
      if (path.ends_with("first-bad.parquet")) {
        second_latch.wait("higher-index failure never settled");
        first_failed = true;
        throw duckdb::IOException("first bad file");
      }
    };
    scoped_task_hook hook(
      *f.connection.context, "ordered-failure", {}, [&] { second_latch.on_stop(); });
    discovery = remote_discovery(
      {"good-0.parquet", "first-bad.parquet", "second-bad.parquet", "good-1.parquet"});
    REQUIRE_THROWS_WITH(f.load(discovery), Catch::Matchers::ContainsSubstring("first bad file"));
    REQUIRE_FALSE(second_latch.timed_out());
    REQUIRE((second_failed && second_latch.settled && first_failed));
    REQUIRE(remote->live_handles == 0);
  }
}

TEST_CASE("Concurrent Iceberg position-delete load prefers file errors over task-start hook errors",
          "[parquet_delete_reader][iceberg][remote]")
{
  delete_fixture f;
  f.set({"threads=2"});
  f.write(100);
  auto discovery = remote_discovery({"first.parquet", "second.parquet"});
  std::atomic<int> starts{0};
  std::atomic<bool> hook_threw{false};
  auto fail_start_at = [&](int target) {
    return [&, target] {
      if (++starts >= target) {
        hook_threw = true;
        throw std::runtime_error("task start hook failed");
      }
    };
  };

  SECTION("file error wins over task-start hook error")
  {
    std::atomic<bool> file_failed{false};
    auto remote         = attach_remote_fs(f);
    remote->before_open = [&](std::string const&) {
      file_failed = true;
      throw duckdb::IOException("file open failed");
    };
    scoped_task_hook hook(*f.connection.context, "fail-second-start", fail_start_at(2), {});
    REQUIRE_THROWS_WITH(f.load(discovery), Catch::Matchers::ContainsSubstring("file open failed"));
    REQUIRE((file_failed && hook_threw));
  }

  SECTION("task-start hook error propagates when no file fails")
  {
    std::atomic<bool> file_failed{false};
    auto remote         = attach_remote_fs(f);
    remote->before_open = [&](std::string const&) {
      file_failed = true;
      throw duckdb::IOException("file open failed");
    };
    scoped_task_hook hook(*f.connection.context, "fail-all-starts", fail_start_at(1), {});
    REQUIRE_THROWS_WITH(f.load(discovery),
                        Catch::Matchers::ContainsSubstring("task start hook failed"));
    REQUIRE_FALSE(file_failed);
  }

  SECTION("EMFILE with task-start hook error retries without opening cancelled slot")
  {
    std::mutex mutex;
    std::string emfile_path;
    int emfile_opens = 0, other_opens = 0;
    auto remote         = attach_remote_fs(f);
    remote->before_open = [&](std::string const& path) {
      std::unique_lock lock(mutex);
      if (emfile_path.empty()) {
        emfile_path = path;
        ++emfile_opens;
        lock.unlock();
        throw_errno(EMFILE, "Cannot open file");
      }
      if (path == emfile_path) {
        ++emfile_opens;
      } else {
        ++other_opens;
        throw duckdb::IOException("cancelled file must not be opened");
      }
    };
    scoped_task_hook hook(*f.connection.context, "emfile-and-start-fail", fail_start_at(2), {});
    REQUIRE_THROWS_WITH(f.load(discovery),
                        Catch::Matchers::ContainsSubstring("task start hook failed"));
    REQUIRE((emfile_opens >= 2 && other_opens == 0 && hook_threw && remote->live_handles == 0));
  }
}

TEST_CASE("Concurrent Iceberg position-delete load handles descriptor limits and file allowance",
          "[parquet_delete_reader][iceberg][remote]")
{
  SECTION("descriptor exhaustion retries serially")
  {
    delete_fixture f;
    f.set({"threads=4"});
    f.write(1000);
    std::mutex mutex;
    std::condition_variable cv;
    int active_handles = 0, peak_handles = 0, descriptor_errors = 0;
    auto remote         = attach_remote_fs(f);
    remote->before_open = [&](std::string const&) {
      std::unique_lock lock(mutex);
      if (active_handles >= 2) {
        ++descriptor_errors;
        cv.notify_all();
        throw_errno(EMFILE, "Cannot open file");
      }
      peak_handles = std::max(peak_handles, ++active_handles);
      cv.notify_all();
      if (descriptor_errors == 0 && active_handles < 2)
        cv.wait_for(lock, std::chrono::seconds(5), [&] {
          return active_handles >= 2 || descriptor_errors > 0;
        });
    };
    remote->on_close = [&] {
      std::lock_guard lock(mutex);
      --active_handles;
      cv.notify_all();
    };
    auto result = f.load(remote_discovery({"a.parquet", "b.parquet", "c.parquet", "d.parquet"}));
    REQUIRE(descriptor_errors > 0);
    REQUIRE(peak_handles <= 2);
    REQUIRE(result->positional_deletes.at("data.parquet").size() == 4000);
    REQUIRE(remote->live_handles == 0);
  }

  SECTION("non-descriptor open error is not retried")
  {
    delete_fixture f;
    f.set({"threads=4"});
    f.write(1000);
    std::atomic<int> missing_opens{0};
    auto remote         = attach_remote_fs(f);
    remote->before_open = [&](std::string const& path) {
      if (path.ends_with("missing.parquet")) {
        ++missing_opens;
        throw_errno(ENOENT, "Cannot open file: " + path);
      }
    };
    REQUIRE_THROWS_WITH(f.load(remote_discovery({"missing.parquet", "a.parquet"})),
                        Catch::Matchers::ContainsSubstring("missing.parquet"));
    REQUIRE(missing_opens == 1);
    REQUIRE(remote->live_handles == 0);
  }

  SECTION("file-descriptor allowance caps concurrency before scheduling")
  {
    delete_fixture f;
    f.set({"threads=4", "debug_file_descriptor_limit=8"});
    f.write(1000);
    std::atomic<int> task_starts{0};
    int peak_handles    = 0;
    auto remote         = attach_remote_fs(f);
    remote->before_open = [&](std::string const&) {
      peak_handles = std::max(peak_handles, remote->live_handles.load() + 1);
    };
    scoped_task_hook hook(*f.connection.context, "count-starts", [&] { ++task_starts; }, {});
    auto result = f.load(remote_discovery({"a.parquet", "b.parquet", "c.parquet", "d.parquet"}));
    REQUIRE(task_starts == 0);
    REQUIRE(peak_handles <= 2);
    REQUIRE(result->positional_deletes.at("data.parquet").size() == 4000);
    REQUIRE(remote->live_handles == 0);
  }

  SECTION("higher-index EIO before lower-index EMFILE is not reopened")
  {
    delete_fixture f;
    f.set({"threads=2"});
    f.write(100);
    std::atomic<int> first_opens{0}, second_opens{0};
    task_settle_latch second_latch;
    auto remote         = attach_remote_fs(f);
    remote->before_open = [&](std::string const& path) {
      if (path.ends_with("second-eio.parquet") && ++second_opens == 1) {
        second_latch.arm();
        throw duckdb::IOException("transient EIO on second file");
      }
      if (path.ends_with("first-emfile.parquet") && ++first_opens == 1) {
        second_latch.wait("higher-index failure never settled");
        throw_errno(EMFILE, "Cannot open file");
      }
    };
    scoped_task_hook hook(
      *f.connection.context, "emfile-and-eio", {}, [&] { second_latch.on_stop(); });
    REQUIRE_THROWS_WITH(f.load(remote_discovery({"first-emfile.parquet", "second-eio.parquet"})),
                        Catch::Matchers::ContainsSubstring("transient EIO on second file"));
    REQUIRE_FALSE(second_latch.timed_out());
    REQUIRE(second_latch.settled);
    REQUIRE(first_opens >= 2);
    REQUIRE(second_opens == 1);
    REQUIRE(remote->live_handles == 0);
  }

  SECTION("higher-index slot stopped after EMFILE is retried serially")
  {
    delete_fixture f;
    f.set({"threads=2", "enable_external_file_cache=false"});
    f.write(6000);
    std::atomic<int> first_opens{0}, second_reads{0};
    std::atomic<bool> first_retried{false}, second_retried{false};
    test_gate second_reading;
    task_settle_latch first_latch;
    auto remote         = attach_remote_fs(f);
    remote->before_open = [&](std::string const& path) {
      if (path.ends_with("first-emfile.parquet")) {
        if (++first_opens == 1) {
          second_reading.wait("second file never started reading");
          first_latch.arm();
          throw_errno(EMFILE, "Cannot open file");
        }
        first_retried = true;
      } else if (path.ends_with("second-stopped.parquet") && first_retried) {
        second_retried = true;
      }
    };
    remote->on_read = [&](std::string const& path, int64_t, duckdb::idx_t) {
      if (!path.ends_with("second-stopped.parquet")) return;
      auto const call = ++second_reads;
      if (call == 1) second_reading.arrive();
      if (call == 2) first_latch.wait();
    };
    scoped_task_hook hook(
      *f.connection.context, "emfile-and-stopped", {}, [&] { first_latch.on_stop(); });
    auto recovered = f.load(remote_discovery({"first-emfile.parquet", "second-stopped.parquet"}));
    REQUIRE_FALSE((second_reading.timed_out || first_latch.timed_out()));
    REQUIRE((first_latch.settled && first_retried && second_retried));
    REQUIRE(recovered->positional_deletes.at("data.parquet").size() == 12000);
    REQUIRE(remote->live_handles == 0);
  }

  SECTION("in-flight sibling EIO beats earlier cooperative stop")
  {
    delete_fixture f;
    f.set({"threads=4", "enable_external_file_cache=false", "disable_parquet_prefetching=true"});
    f.write(4096);
    std::atomic<int> first_opens{0}, second_opens{0}, parked{0};
    test_gate two_parked{2};
    task_settle_latch first_latch, stop_latch;
    auto remote         = attach_remote_fs(f);
    remote->before_open = [&](std::string const& path) {
      if (path.ends_with("first-emfile.parquet") && ++first_opens == 1) {
        two_parked.wait("two sibling row-group reads never parked");
        first_latch.arm();
        throw_errno(EMFILE, "Cannot open file");
      } else if (path.ends_with("second-eio.parquet")) {
        ++second_opens;
      }
    };
    remote->on_read = [&](std::string const& path, int64_t count, duckdb::idx_t offset) {
      if (!path.ends_with("second-eio.parquet") || !remote->is_data_read(count, offset)) return;
      auto const role = ++parked;
      if (role == 1) stop_latch.arm();
      if (role <= 2) two_parked.arrive();
      if (role == 1) {
        first_latch.wait("first file EMFILE never settled");
      } else if (role == 2) {
        stop_latch.wait("stopped sibling worker never settled");
        throw_errno(EIO, "in-flight EIO on second file");
      }
    };
    scoped_task_hook hook(*f.connection.context, "sibling-stop-and-eio", {}, [&] {
      first_latch.on_stop();
      stop_latch.on_stop();
    });
    REQUIRE_THROWS_WITH(f.load(remote_discovery({"first-emfile.parquet", "second-eio.parquet"})),
                        Catch::Matchers::ContainsSubstring("in-flight EIO on second file"));
    REQUIRE_FALSE((two_parked.timed_out || first_latch.timed_out() || stop_latch.timed_out()));
    REQUIRE((first_latch.settled && stop_latch.settled));
    REQUIRE(second_opens == 2);
    REQUIRE(remote->live_handles == 0);
  }

  SECTION("in-flight EIO beats earlier same-file EMFILE")
  {
    delete_fixture f;
    f.set({"threads=4", "enable_external_file_cache=false", "disable_parquet_prefetching=true"});
    f.write(4096);
    std::atomic<int> mixed_opens{0}, roles{0};
    std::atomic<bool> eio_thrown{false};
    task_settle_latch emfile_latch;
    auto remote         = attach_remote_fs(f);
    remote->before_open = [&](std::string const& path) {
      if (path.ends_with("mixed.parquet")) ++mixed_opens;
    };
    remote->on_read = [&](std::string const& path, int64_t count, duckdb::idx_t offset) {
      if (!path.ends_with("mixed.parquet") || !remote->is_data_read(count, offset)) return;
      auto const role = ++roles;
      if (role == 1) {
        emfile_latch.wait("same-file EMFILE worker never settled");
        eio_thrown = true;
        throw_errno(EIO, "in-flight mixed EIO");
      } else if (role == 2) {
        emfile_latch.arm();
        throw_errno(EMFILE, "one-shot EMFILE on data read");
      }
    };
    scoped_task_hook hook(
      *f.connection.context, "same-file-mixed", {}, [&] { emfile_latch.on_stop(); });
    REQUIRE_THROWS_WITH(f.load(remote_discovery({"mixed.parquet", "good.parquet"})),
                        Catch::Matchers::ContainsSubstring("in-flight mixed EIO"));
    REQUIRE_FALSE(emfile_latch.timed_out());
    REQUIRE((emfile_latch.settled && eio_thrown));
    REQUIRE(mixed_opens == 2);
    REQUIRE(remote->live_handles == 0);
  }
}

TEST_CASE("Parquet delete prefetch keeps a stopped row group's batch index",
          "[parquet_delete_reader][remote]")
{
  delete_fixture f;
  f.set(
    {"threads=2", "async_threads=2", "read_ahead_depth=3", "disable_parquet_prefetching=false"});
  f.write(4096);
  auto remote = attach_remote_fs(f);
  f.path      = "delete-remote://bucket/stopped-group.parquet";
  REQUIRE_FALSE(f.connection.Query("CALL enable_logging('ReadAheadBudget')")->HasError());

  // Hold group 0 in verify until the other worker has pushed group 1 and tries to claim again.
  test_gate first_claimed, second_pushed;
  std::once_flag choose_first;
  std::thread::id first, second;
  std::atomic<unsigned> verifications{0};
  bool scanning = false;
  parquet_delete_read_options options;
  options.check_stop = [&] {
    if (!scanning) return;
    auto const self = std::this_thread::get_id();
    std::call_once(choose_first, [&] { first = self; });
    if (self == first) return;
    first_claimed.wait("group 0 was never claimed");
    // Async I/O also checks for stops, possibly before the job reaches the queue.
    if (self == second) second_pushed.arrive();
  };
  options.verify_remote = [&](auto&) {
    if (!scanning) return;
    // Each group verifies once during scheduling. A second stop during decode
    // could hide a failure to record the original stop.
    if (++verifications > 2) throw std::logic_error("verification after cooperative stop");
    if (std::this_thread::get_id() == first) {
      first_claimed.arrive();
      second_pushed.wait("group 1 was never pushed");
      throw parquet_delete_read_stopped("stopped after claiming group 0");
    }
    second = std::this_thread::get_id();
  };
  auto bind = [&](auto const& columns, uint64_t rows) {
    scanning = true;
    return position_projection(columns, rows);
  };
  std::atomic<bool> decoded{false};
  options.after_decode_for_testing = [&] { decoded = true; };
  REQUIRE_THROWS_AS(f.read(options, bind, [](auto&) {}), parquet_delete_read_stopped);
  REQUIRE(verifications == 2);
  REQUIRE_FALSE(decoded);
  REQUIRE(remote->live_handles == 0);

  // DuckDB logs once per PushJob. A missing job is a bug even if the peer observed the stop
  // before reaching its gap check.
  auto jobs = f.connection.Query("SELECT * FROM duckdb_logs WHERE type = 'ReadAheadBudget'");
  REQUIRE_FALSE(jobs->HasError());
  REQUIRE(jobs->RowCount() == 2);
}

TEST_CASE("Parquet delete prefetch preserves in-flight EIO and cooperative stop type",
          "[parquet_delete_reader][remote]")
{
  delete_fixture f;
  f.set({"threads=1",
         "async_threads=2",
         "enable_external_file_cache=false",
         "disable_parquet_prefetching=false",
         "read_ahead_depth=2"});
  f.write(8192);

  static thread_local int task_depth = 0;
  auto const caller_thread           = std::this_thread::get_id();
  std::atomic<bool> inject_eio{true}, first_bg_admitted{false}, async_eio_read{false},
    stop_armed{false};
  test_gate eio_parked;
  task_settle_latch stop_latch;

  auto remote     = attach_remote_fs(f);
  remote->on_read = [&](std::string const&, int64_t count, duckdb::idx_t offset) {
    if (!inject_eio || std::this_thread::get_id() == caller_thread ||
        !remote->is_data_read(count, offset) || async_eio_read.exchange(true))
      return;
    eio_parked.arrive();
    stop_latch.wait("stopped async prefetch task never settled");
    throw_errno(EIO, "prefetch in-flight EIO");
  };
  f.path = "delete-remote://bucket/prefetch.parquet";

  scoped_task_hook hook(
    *f.connection.context,
    "prefetch-stop-eio",
    [] { ++task_depth; },
    [&] {
      --task_depth;
      stop_latch.on_stop();
    });

  parquet_delete_read_options eio_opts;
  eio_opts.check_stop = [&] {
    if (task_depth <= 0 || stop_armed.load()) return;
    if (std::this_thread::get_id() != caller_thread && !first_bg_admitted.exchange(true)) return;
    eio_parked.wait("async EIO read never parked");
    if (stop_armed.exchange(true)) return;
    stop_latch.arm();
    throw parquet_delete_read_stopped("stopped during async prefetch");
  };
  REQUIRE_THROWS_WITH(f.read(eio_opts, position_projection, [](auto&) {}),
                      Catch::Matchers::ContainsSubstring("prefetch in-flight EIO"));
  REQUIRE_FALSE((eio_parked.timed_out || stop_latch.timed_out()));
  REQUIRE((async_eio_read && stop_latch.settled));
  REQUIRE(remote->live_handles == 0);

  inject_eio = false;
  std::atomic<bool> prefetch_stop_thrown{false};
  parquet_delete_read_options stop_opts;
  stop_opts.check_stop = [&] {
    if (task_depth > 0) {
      prefetch_stop_thrown = true;
      throw parquet_delete_read_stopped("cooperative stop only");
    }
  };
  REQUIRE_THROWS_AS(f.read(stop_opts, position_projection, [](auto&) {}),
                    parquet_delete_read_stopped);
  REQUIRE(prefetch_stop_thrown);
  REQUIRE(remote->live_handles == 0);
}

TEST_CASE("Parquet delete allocation and OOM regressions", "[parquet_delete_reader][iceberg]")
{
  delete_fixture f;
#if SIRIUS_DELETE_ALLOC_PRELOAD
  if (run_with_host_allocation_helper("Parquet delete allocation and OOM regressions", f.directory))
    return;
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  auto largest_alloc = [](auto&& fn) -> std::size_t {
    fault obs(fault::every_allocation_scope, 0);
    fn();
    (void)obs.stop();
    return obs.largest();
  };
#else
  auto largest_alloc = [](auto&& fn) -> std::size_t {
    fn();
    return 0;
  };
#endif
  f.set({"threads=1"});

  // Classifying a non-DuckDB consumer bad_alloc must not allocate.
  f.write(12);
  bool caught_oom = false;
#if SIRIUS_DELETE_ALLOC_PRELOAD
  std::optional<fault> oom_fault;
#endif
  try {
    f.read({}, position_projection, [&](duckdb::DataChunk&) {
#if SIRIUS_DELETE_ALLOC_PRELOAD
      oom_fault.emplace(fault::every_allocation_scope, 1);
#endif
      throw std::bad_alloc();
    });
  } catch (std::bad_alloc const&) {
    caught_oom = true;
  }
#if SIRIUS_DELETE_ALLOC_PRELOAD
  REQUIRE((oom_fault.has_value() && oom_fault->stop() == 0 && !oom_fault->fired()));
  oom_fault.reset();
#endif
  REQUIRE(caught_oom);

#if SIRIUS_DELETE_ALLOC_PRELOAD
  // Arm only after constructing the exception, so the fault targets classification.
  auto read_with_fault = [&](std::exception_ptr const& cause) {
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

  auto const stop = std::make_exception_ptr(parquet_delete_read_stopped("typed stop under OOM"));
  REQUIRE_THROWS_AS(read_with_fault(stop), parquet_delete_read_stopped);
  REQUIRE(oom_fault.has_value());
  REQUIRE_FALSE(oom_fault->fired());
  oom_fault.reset();

  for (int code : {EMFILE, ENFILE, EIO}) {
    auto const io_error = std::make_exception_ptr(
      duckdb::IOException({{"errno", std::to_string(code)}}, "preconstructed DuckDB IO error"));
    REQUIRE_THROWS_AS(read_with_fault(io_error), std::bad_alloc);
    REQUIRE(oom_fault.has_value());
    REQUIRE(oom_fault->fired());
    oom_fault.reset();

    // The outer retry decision must also fail closed if it cannot parse the error.
    REQUIRE(is_descriptor_exhausted_error(io_error) == (code != EIO));
    fault lookup(fault::every_allocation_scope, 1);
    auto const retry = is_descriptor_exhausted_error(io_error);
    (void)lookup.stop();
    REQUIRE(lookup.fired());
    REQUIRE_FALSE(retry);
  }
#endif

  // Single-run append moves without allocating a second buffer; two-run append is the control.
  constexpr std::size_t large_count                  = 262144;
  [[maybe_unused]] constexpr std::size_t large_bytes = large_count * sizeof(int64_t);
  std::vector<int64_t> large_positions(large_count);
  std::iota(large_positions.begin(), large_positions.end(), int64_t{0});
  auto const* const single_data = large_positions.data();
  std::vector<position_delete_run> single_run;
  single_run.push_back({0, "single.parquet", std::move(large_positions)});
  std::unordered_map<std::string, std::vector<int64_t>> positions;
  [[maybe_unused]] auto const single_largest =
    largest_alloc([&] { append_position_delete_runs(std::move(single_run), positions); });
  REQUIRE(positions.at("single.parquet").data() == single_data);
  REQUIRE(positions.at("single.parquet").size() == large_count);
  std::vector<position_delete_run> two_runs;
  two_runs.push_back({0, "two.parquet", std::vector<int64_t>(large_count / 2, 1)});
  two_runs.push_back({1, "two.parquet", std::vector<int64_t>(large_count / 2, 2)});
  [[maybe_unused]] auto const two_run_largest =
    largest_alloc([&] { append_position_delete_runs(std::move(two_runs), positions); });
  REQUIRE(positions.at("two.parquet").size() == large_count);
#if SIRIUS_DELETE_ALLOC_PRELOAD
  REQUIRE(single_largest < large_bytes);
  REQUIRE(two_run_largest >= large_bytes);
#endif

  // Rejected paths are discarded during decode (not buffered) while keeping null checks.
  std::filesystem::remove(f.path);
  f.write_sql(f.path,
              "SELECT 'inactive.parquet' AS file_path, i::BIGINT AS pos FROM range(262144) t(i) "
              "UNION ALL SELECT 'active.parquet', i::BIGINT FROM range(16) t(i)",
              large_count + 16);
  iceberg_delete_discovery filtered;
  filtered.positional_delete_files = {f.path};
  filtered.position_order          = position_delete_order{
             .delete_files      = {1},
             .delete_partitions = {0},
             .data_files        = {{"active.parquet", 0}},
  };
  std::shared_ptr<IcebergDeleteData const> filtered_result;
  [[maybe_unused]] auto const filtered_largest =
    largest_alloc([&] { filtered_result = f.load(filtered, "filtered-table"); });
  iceberg_delete_discovery unfiltered{.positional_delete_files = {f.path}};
  std::shared_ptr<IcebergDeleteData const> all;
  [[maybe_unused]] auto const unfiltered_largest =
    largest_alloc([&] { all = f.load(unfiltered, "unfiltered-table"); });
  REQUIRE(all->positional_deletes.at("inactive.parquet").size() == large_count);
#if SIRIUS_DELETE_ALLOC_PRELOAD
  REQUIRE(filtered_largest < large_bytes);
  REQUIRE(unfiltered_largest >= large_bytes);
#endif
  REQUIRE(filtered_result->positional_deletes.size() == 1);
  std::vector<int64_t> expected(16);
  std::iota(expected.begin(), expected.end(), 0);
  REQUIRE(filtered_result->positional_deletes.at("active.parquet") == expected);

  std::filesystem::remove(f.path);
  f.write_sql(f.path,
              "SELECT 'inactive.parquet' AS file_path, CAST(NULL AS BIGINT) AS pos "
              "UNION ALL SELECT 'active.parquet', 1::BIGINT");
  REQUIRE_THROWS_WITH(f.load(filtered, "filtered-null-table"),
                      Catch::Matchers::ContainsSubstring("Invalid null position delete"));
}

TEST_CASE("Concurrent Iceberg position-delete scans coordinate shared open-file window claims",
          "[parquet_delete_reader][remote]")
{
  constexpr duckdb::idx_t fd_limit = 32;
  auto const budget                = duckdb::FileSystem::GetFileDescriptorShare(fd_limit);
  REQUIRE(budget == 4);
  REQUIRE(duckdb::ReadAheadOpenFile::Count() == 0);

  delete_fixture fa, fb;
  for (auto* f : {&fa, &fb}) {
    f->set({"threads=4", "enable_external_file_cache=false", "debug_file_descriptor_limit=32"});
    f->write(1000);
  }

  test_gate a_started, b_opened;
  std::atomic<duckdb::idx_t> count_at_a{0}, peak{0};
  std::atomic<int> b_starts{0}, b_starts_at_open{0};
  std::atomic<bool> b_first{false};
  auto record_peak = [&] {
    auto cur = duckdb::ReadAheadOpenFile::Count();
    auto p   = peak.load();
    while (cur > p && !peak.compare_exchange_weak(p, cur)) {}
  };

  auto remote_a         = attach_remote_fs(fa);
  auto remote_b         = attach_remote_fs(fb);
  remote_a->before_open = [&](std::string const&) { record_peak(); };
  remote_b->before_open = [&](std::string const&) {
    record_peak();
    if (!b_first.exchange(true)) {
      b_starts_at_open = b_starts.load();
      b_opened.arrive();
    }
  };

  scoped_task_hook hook_a(
    *fa.connection.context,
    "budget-a",
    [&] {
      duckdb::idx_t zero = 0;
      if (count_at_a.compare_exchange_strong(zero, duckdb::ReadAheadOpenFile::Count())) {
        record_peak();
        a_started.arrive();
      }
      b_opened.wait();
    },
    {});
  scoped_task_hook hook_b(*fb.connection.context, "budget-b", [&] { ++b_starts; }, {});

  auto da    = remote_discovery({"a0.parquet", "a1.parquet", "a2.parquet", "a3.parquet"});
  auto db    = remote_discovery({"b0.parquet", "b1.parquet", "b2.parquet", "b3.parquet"});
  auto fut_a = std::async(std::launch::async, [&] { return fa.load(da, "budget-table-a"); });
  a_started.wait();
  auto res_b = fb.load(db, "budget-table-b");
  auto res_a = fut_a.get();

  REQUIRE_FALSE((a_started.timed_out || b_opened.timed_out));
  REQUIRE(count_at_a == budget);
  REQUIRE(b_starts_at_open == 0);
  REQUIRE(peak <= budget + 1);
  REQUIRE(res_a->positional_deletes.at("data.parquet").size() == 4000);
  REQUIRE(res_b->positional_deletes.at("data.parquet").size() == 4000);
  REQUIRE((remote_a->live_handles == 0 && remote_b->live_handles == 0));
  REQUIRE(duckdb::ReadAheadOpenFile::Count() == 0);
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
    options.expected_footer_size =
      duckdb::Load<uint32_t>(duckdb::const_data_ptr_cast(remote.bytes.data() + offset));
    f.read(options, position_projection, [](auto&) {});

    // Replace the trailer while retaining the size and modification time.
    ++remote.generation;
    remote.bytes[offset] ^= 1;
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
