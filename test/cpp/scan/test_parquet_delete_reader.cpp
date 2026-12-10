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
#include <duckdb/storage/external_file_cache/caching_file_system.hpp>
#include <op/scan/iceberg_metadata_reader.hpp>
#include <op/scan/parquet_delete_reader.hpp>
#include <parquet_extension.hpp>
#include <parquet_reader.hpp>
#include <utils/local_ioctx.hpp>
#include <utils/s3_backend.hpp>

#include <algorithm>
#include <array>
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
#include <numeric>
#include <optional>
#include <set>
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
  void write(uint64_t rows)
  {
    auto escaped = duckdb::StringUtil::Replace(path, "'", "''");
    auto result  = connection.Query(
      "COPY (SELECT i::BIGINT AS pos, 'data.parquet' AS file_path, "
       "(i % 3)::BIGINT AS _ducklake_internal_snapshot_id FROM range(" +
      std::to_string(rows) + ") t(i)) TO '" + escaped + "' (FORMAT PARQUET, ROW_GROUP_SIZE 2048)");
    REQUIRE_FALSE(result->HasError());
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
  // The row groups came back in the file's order, whichever worker read them: nothing to sort.
  REQUIRE(result->position_sets_sorted == 0);

  // A file that is not sorted by position, which the Iceberg rule forbids, is still applied in
  // order.
  auto escaped = duckdb::StringUtil::Replace(f.path, "'", "''");
  std::filesystem::remove(f.path);
  REQUIRE_FALSE(f.connection
                  .Query("COPY (SELECT 'data.parquet' AS file_path, (9999 - i)::BIGINT AS pos FROM "
                         "range(10000) t(i)) TO '" +
                         escaped + "' (FORMAT PARQUET, ROW_GROUP_SIZE 2048)")
                  ->HasError());
  result = load_delete_payload(*f.connection.context, "test-table", io, discovery);
  REQUIRE(result->positional_deletes.at("data.parquet") == ascending);
  REQUIRE(result->position_sets_sorted == 1);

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
    auto written =
      f.connection.Query("COPY (SELECT 'data.parquet' AS file_path, " + std::string(expression) +
                         " AS pos) TO '" + escaped + "' (FORMAT PARQUET)");
    REQUIRE_FALSE(written->HasError());
    REQUIRE_THROWS(load_delete_payload(*f.connection.context, "test-table", io, discovery));
  }
}

TEST_CASE("Iceberg position deletes keep the file's order and sort only unordered positions",
          "[parquet_delete_reader][iceberg]")
{
  // Row groups in the order two workers could hand them over; group 2 spans two data files.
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
  REQUIRE_FALSE(sort_delete_positions_if_unordered(positions.at("a.parquet")));

  // A data file whose rows come back after another's reuses its run of that row group. A run
  // for every switch would cost a file that alternates between data files one run per row.
  position_delete_run_builder worker;
  worker.positions_of(0, "a.parquet").push_back(1);
  worker.positions_of(0, "b.parquet").push_back(2);
  worker.positions_of(0, "a.parquet").push_back(3);
  worker.positions_of(1, "a.parquet").push_back(4);
  REQUIRE(worker.runs.size() == 3);
  REQUIRE(worker.runs[0].positions == std::vector<int64_t>{1, 3});
  REQUIRE(worker.runs[2].row_group == 1);
  REQUIRE(worker.runs[2].positions == std::vector<int64_t>{4});

  // A single run for an unseen data file moves its buffer into the map without allocating a copy.
  std::vector<int64_t> single_positions{10, 20, 30, 40};
  auto const* const single_data = single_positions.data();
  std::vector<position_delete_run> single_run;
  single_run.push_back({0, "c.parquet", std::move(single_positions)});
  REQUIRE(single_run[0].positions.data() == single_data);
  append_position_delete_runs(std::move(single_run), positions);
  REQUIRE(positions.at("c.parquet").data() == single_data);
  REQUIRE(positions.at("c.parquet") == std::vector<int64_t>{10, 20, 30, 40});

  // Repeated and negative legacy positions are kept.
  std::vector<int64_t> unordered{5, -1, 5, 2};
  REQUIRE(sort_delete_positions_if_unordered(unordered));
  REQUIRE(unordered == std::vector<int64_t>{-1, 2, 5, 5});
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
  std::function<void()> before_read;
  std::string bytes;
  duckdb::timestamp_t last_modified{0};
  uint64_t generation = 1;
  // Files of one scan are opened and closed on several threads.
  std::atomic<int> live_handles{0};
  bool versioned                          = true;
  duckdb::ClientContext* expected_context = nullptr;
  explicit delete_remote_fs(std::string const& path)
  {
    std::ifstream input(path, std::ios::binary);
    bytes.assign(std::istreambuf_iterator<char>(input), {});
  }
  duckdb::unique_ptr<duckdb::FileHandle> OpenFile(
    std::string const& path,
    duckdb::FileOpenFlags flags,
    duckdb::optional_ptr<duckdb::FileOpener> opener) override
  {
    if (duckdb::FileOpener::TryGetClientContext(opener).get() != expected_context)
      throw duckdb::IOException("Wrong caller context");
    return duckdb::make_uniq<remote_handle>(*this, path, flags);
  }
  void Read(duckdb::FileHandle& h, void* buffer, int64_t count, duckdb::idx_t offset) override
  {
    if (before_read) before_read();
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
// Holds the first read of a delete file until a second delete file is being read as well.
class concurrent_read_probe_fs final : public delete_remote_fs {
 public:
  using delete_remote_fs::delete_remote_fs;
  void Read(duckdb::FileHandle& h, void* buffer, int64_t count, duckdb::idx_t offset) override
  {
    {
      std::unique_lock lock(mutex);
      ++readers[h.path];
      most = std::max(most, readers.size());
      cv.notify_all();
      if (!gave_up && !cv.wait_for(lock, std::chrono::seconds(5), [&] { return most >= 2; }))
        gave_up = true;
    }
    delete_remote_fs::Read(h, buffer, count, offset);
    std::lock_guard lock(mutex);
    if (--readers[h.path] == 0) readers.erase(h.path);
  }
  std::mutex mutex;
  std::condition_variable cv;
  std::map<std::string, int> readers;
  std::size_t most = 0;
  bool gave_up     = false;
};
}  // namespace

TEST_CASE("Iceberg position-delete files of one scan are read at the same time",
          "[parquet_delete_reader][iceberg][remote]")
{
  delete_fixture f;
  REQUIRE_FALSE(f.connection.Query("SET threads=4")->HasError());
  f.write(1000);
  auto fs                = duckdb::make_uniq<concurrent_read_probe_fs>(f.path);
  auto& probe            = *fs;
  probe.expected_context = f.connection.context.get();
  f.db.GetFileSystem().RegisterSubSystem(std::move(fs));
  iceberg_delete_discovery discovery;
  for (auto name : {"a", "b", "c", "d"})
    discovery.positional_delete_files.push_back("delete-remote://bucket/" + std::string(name) +
                                                ".parquet");
  auto io     = sirius::test::make_test_local_ioctx();
  auto result = load_delete_payload(*f.connection.context, "remote-table", io, discovery);
  // A one-by-one read never has two files open for reading: it would wait out the probe instead.
  REQUIRE(probe.most >= 2);
  REQUIRE(result->positional_deletes.at("data.parquet").size() == 4000);
  REQUIRE(probe.live_handles == 0);
}

namespace {
struct task_hook_state final : duckdb::ClientContextState {
  std::function<void()> on_start;
  std::function<void()> on_stop;
  void OnTaskStart(duckdb::ClientContext&) override
  {
    if (on_start) on_start();
  }
  void OnTaskStop(duckdb::ClientContext&) override
  {
    if (on_stop) on_stop();
  }
};

struct scoped_task_hook {
  duckdb::ClientContext& context;
  std::string key;
  duckdb::shared_ptr<task_hook_state> state;
  scoped_task_hook(duckdb::ClientContext& ctx,
                   std::string key_p,
                   std::function<void()> on_start,
                   std::function<void()> on_stop)
    : context(ctx), key(std::move(key_p)), state(duckdb::make_shared_ptr<task_hook_state>())
  {
    state->on_start = std::move(on_start);
    state->on_stop  = std::move(on_stop);
    context.registered_state->Insert(key, state);
  }
  ~scoped_task_hook() { context.registered_state->Remove(key); }
};

// Once armed: waits for a sibling read before failing `first.parquet`, then holds later sibling
// reads until the failing task has published its error and exited.
class stop_probe_fs final : public delete_remote_fs {
 public:
  using delete_remote_fs::delete_remote_fs;
  duckdb::unique_ptr<duckdb::FileHandle> OpenFile(
    std::string const& path,
    duckdb::FileOpenFlags flags,
    duckdb::optional_ptr<duckdb::FileOpener> opener) override
  {
    if (armed && path.ends_with("first.parquet")) {
      std::unique_lock lock(mutex);
      if (!cv.wait_for(lock, std::chrono::seconds(5), [&] { return reads > 0; })) {
        rendezvous_timed_out = true;
        throw duckdb::IOException("sibling file never started reading");
      }
      failing_thread = std::this_thread::get_id();
      throw duckdb::IOException("first file is missing");
    }
    return delete_remote_fs::OpenFile(path, flags, opener);
  }
  void Read(duckdb::FileHandle& h, void* buffer, int64_t count, duckdb::idx_t offset) override
  {
    {
      std::unique_lock lock(mutex);
      ++reads;
      cv.notify_all();
      if (armed && reads > 1 && !error_published) {
        if (!cv.wait_for(lock, std::chrono::seconds(5), [&] { return error_published; }))
          publish_timed_out = true;
      }
    }
    delete_remote_fs::Read(h, buffer, count, offset);
  }
  void on_task_stop()
  {
    std::lock_guard lock(mutex);
    if (failing_thread && std::this_thread::get_id() == *failing_thread) {
      error_published = true;
      cv.notify_all();
    }
  }
  std::mutex mutex;
  std::condition_variable cv;
  std::size_t reads = 0;
  std::optional<std::thread::id> failing_thread;
  bool armed                = false;
  bool error_published      = false;
  bool rendezvous_timed_out = false;
  bool publish_timed_out    = false;
};

// Holds `first-bad.parquet` until `second-bad.parquet` has failed and settled its task.
class ordered_failure_fs final : public delete_remote_fs {
 public:
  using delete_remote_fs::delete_remote_fs;
  duckdb::unique_ptr<duckdb::FileHandle> OpenFile(
    std::string const& path,
    duckdb::FileOpenFlags flags,
    duckdb::optional_ptr<duckdb::FileOpener> opener) override
  {
    if (path.ends_with("second-bad.parquet")) {
      {
        std::lock_guard lock(mutex);
        second_failed = true;
        second_thread = std::this_thread::get_id();
      }
      throw duckdb::IOException("second bad file");
    }
    if (path.ends_with("first-bad.parquet")) {
      std::unique_lock lock(mutex);
      if (!cv.wait_for(lock, std::chrono::seconds(5), [&] { return second_settled; })) {
        timed_out = true;
        throw duckdb::IOException("higher-index failure never settled");
      }
      first_failed = true;
      throw duckdb::IOException("first bad file");
    }
    return delete_remote_fs::OpenFile(path, flags, opener);
  }
  void on_task_stop()
  {
    std::lock_guard lock(mutex);
    if (second_thread && std::this_thread::get_id() == *second_thread) {
      second_settled = true;
      cv.notify_all();
    }
  }
  std::mutex mutex;
  std::condition_variable cv;
  std::optional<std::thread::id> second_thread;
  bool first_failed   = false;
  bool second_failed  = false;
  bool second_settled = false;
  bool timed_out      = false;
};

// Enforces a fixed cap on simultaneously open handles, throwing EMFILE when exceeded and ENOENT
// for a configured missing path suffix.
class limited_handle_fs final : public delete_remote_fs {
 public:
  using delete_remote_fs::delete_remote_fs;
  struct limited_handle final : remote_handle {
    limited_handle(limited_handle_fs& fs, std::string path, duckdb::FileOpenFlags flags)
      : remote_handle(fs, std::move(path), flags), limited_owner(fs)
    {
    }
    ~limited_handle() override
    {
      std::lock_guard lock(limited_owner.handle_mutex);
      --limited_owner.active_handles;
      limited_owner.handle_cv.notify_all();
    }
    limited_handle_fs& limited_owner;
  };
  duckdb::unique_ptr<duckdb::FileHandle> OpenFile(
    std::string const& path,
    duckdb::FileOpenFlags flags,
    duckdb::optional_ptr<duckdb::FileOpener> opener) override
  {
    if (duckdb::FileOpener::TryGetClientContext(opener).get() != expected_context)
      throw duckdb::IOException("Wrong caller context");
    if (!missing_suffix.empty() && path.ends_with(missing_suffix)) {
      ++missing_opens;
      throw duckdb::IOException(
        {{"errno", std::to_string(ENOENT)}}, "Cannot open file \"%s\": %s", path, strerror(ENOENT));
    }
    std::unique_lock lock(handle_mutex);
    if (active_handles >= max_handles) {
      ++descriptor_errors;
      handle_cv.notify_all();
      throw duckdb::IOException(
        {{"errno", std::to_string(EMFILE)}}, "Cannot open file \"%s\": %s", path, strerror(EMFILE));
    }
    ++active_handles;
    peak_handles = std::max(peak_handles, active_handles);
    handle_cv.notify_all();
    // Hold the first concurrent footer open until a second file takes the other handle so both
    // hit EMFILE when opening their scan handles.
    if (collide_first_opens && descriptor_errors == 0 && active_handles < max_handles) {
      handle_cv.wait_for(lock, std::chrono::seconds(5), [&] {
        return active_handles >= max_handles || descriptor_errors > 0;
      });
    }
    lock.unlock();
    return duckdb::make_uniq<limited_handle>(*this, path, flags);
  }
  std::mutex handle_mutex;
  std::condition_variable handle_cv;
  int max_handles       = 2;
  int active_handles    = 0;
  int peak_handles      = 0;
  int descriptor_errors = 0;
  std::atomic<int> missing_opens{0};
  bool collide_first_opens = false;
  std::string missing_suffix;
};
}  // namespace

TEST_CASE("A failing Iceberg position-delete file stops the files listed after it",
          "[parquet_delete_reader][iceberg][remote]")
{
  delete_fixture f;
  REQUIRE_FALSE(f.connection.Query("SET threads=2")->HasError());
  // Every row group is read from the file system, so the reads count how far a file got.
  REQUIRE_FALSE(f.connection.Query("SET enable_external_file_cache=false")->HasError());
  f.write(200000);
  auto fs                = duckdb::make_uniq<stop_probe_fs>(f.path);
  auto& probe            = *fs;
  probe.expected_context = f.connection.context.get();
  f.db.GetFileSystem().RegisterSubSystem(std::move(fs));
  auto io = sirius::test::make_test_local_ioctx();

  iceberg_delete_discovery whole;
  whole.positional_delete_files.push_back("delete-remote://bucket/whole.parquet");
  load_delete_payload(*f.connection.context, "remote-table", io, whole);
  auto const whole_file_reads = probe.reads;
  REQUIRE(whole_file_reads > 20);

  probe.reads = 0;
  probe.armed = true;
  scoped_task_hook hook(*f.connection.context, "stop-probe", {}, [&] { probe.on_task_stop(); });
  iceberg_delete_discovery discovery;
  discovery.positional_delete_files.push_back("delete-remote://bucket/first.parquet");
  discovery.positional_delete_files.push_back("delete-remote://bucket/second.parquet");
  REQUIRE_THROWS_WITH(load_delete_payload(*f.connection.context, "remote-table", io, discovery),
                      Catch::Matchers::ContainsSubstring("first file is missing"));
  REQUIRE_FALSE(probe.rendezvous_timed_out);
  REQUIRE_FALSE(probe.publish_timed_out);
  REQUIRE(probe.reads >= 1);
  REQUIRE(probe.reads < whole_file_reads / 2);
  REQUIRE(probe.live_handles == 0);
}

TEST_CASE("Iceberg position-delete files merge and fail as a one-by-one read would",
          "[parquet_delete_reader][iceberg]")
{
  delete_fixture f;
  // A window is as wide as the thread count: files are only read at once on several threads.
  REQUIRE_FALSE(f.connection.Query("SET threads=4")->HasError());
  auto io    = sirius::test::make_test_local_ioctx();
  auto write = [&](std::string const& name, std::string const& select) {
    auto file    = (f.directory / name).string();
    auto escaped = duckdb::StringUtil::Replace(file, "'", "''");
    REQUIRE_FALSE(
      f.connection
        .Query("COPY (" + select + ") TO '" + escaped + "' (FORMAT PARQUET, ROW_GROUP_SIZE 2048)")
        ->HasError());
    return file;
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
    auto result = load_delete_payload(*f.connection.context, "test-table", io, discovery);
    REQUIRE(result->positional_deletes == expected);
  }

  SECTION("sequence and partition filtering applies per delete file across windows")
  {
    REQUIRE_FALSE(f.connection.Query("SET threads=2")->HasError());
    // Six files across three 2-file windows; window 1 flips applicability relative to window 0,
    // and both data files appear in older/newer and cross-partition delete files.
    discovery.positional_delete_files = {
      write("o0.parquet",
            "SELECT 'data-a.parquet' AS file_path, 100::BIGINT AS pos UNION ALL "
            "SELECT 'data-b.parquet', 200::BIGINT"),
      write("o1.parquet",
            "SELECT 'data-a.parquet' AS file_path, 1::BIGINT AS pos UNION ALL "
            "SELECT 'data-a.parquet', 2::BIGINT UNION ALL "
            "SELECT 'data-b.parquet', 201::BIGINT"),
      write("o2.parquet",
            "SELECT 'data-a.parquet' AS file_path, 3::BIGINT AS pos UNION ALL "
            "SELECT 'data-a.parquet', 4::BIGINT"),
      write("o3.parquet", "SELECT 'data-a.parquet' AS file_path, 101::BIGINT AS pos"),
      write("o4.parquet",
            "SELECT 'data-b.parquet' AS file_path, 10::BIGINT AS pos UNION ALL "
            "SELECT 'data-b.parquet', 11::BIGINT UNION ALL "
            "SELECT 'data-a.parquet', 102::BIGINT"),
      write("o5.parquet", "SELECT 'data-b.parquet' AS file_path, 103::BIGINT AS pos"),
    };
    position_delete_order order;
    order.delete_files       = {4, 5, 6, 3, 2, 1};
    order.delete_partitions  = {1, 1, 1, 1, 2, 2};
    order.data_files         = {{"data-a.parquet", 1}, {"data-b.parquet", 2}};
    order.newer_data_files   = {{"data-a.parquet", 5}, {"data-b.parquet", 2}};
    discovery.position_order = std::move(order);

    auto concurrent = load_delete_payload(*f.connection.context, "test-table", io, discovery);
    std::unordered_map<std::string, std::vector<int64_t>> const expected{
      {"data-a.parquet", {1, 2, 3, 4}},
      {"data-b.parquet", {10, 11}},
    };
    REQUIRE(concurrent->positional_deletes == expected);

    REQUIRE_FALSE(f.connection.Query("SET threads=1")->HasError());
    auto serial = load_delete_payload(*f.connection.context, "test-table", io, discovery);
    REQUIRE(concurrent->positional_deletes == serial->positional_deletes);
  }

  SECTION("the first failing file in list order is the one reported")
  {
    f.write(100);
    auto fs                = duckdb::make_uniq<ordered_failure_fs>(f.path);
    auto& probe            = *fs;
    probe.expected_context = f.connection.context.get();
    f.db.GetFileSystem().RegisterSubSystem(std::move(fs));
    scoped_task_hook hook(
      *f.connection.context, "ordered-failure", {}, [&] { probe.on_task_stop(); });
    discovery.positional_delete_files = {
      "delete-remote://bucket/good-0.parquet",
      "delete-remote://bucket/first-bad.parquet",
      "delete-remote://bucket/second-bad.parquet",
      "delete-remote://bucket/good-1.parquet",
    };
    REQUIRE_THROWS_WITH(load_delete_payload(*f.connection.context, "remote-table", io, discovery),
                        Catch::Matchers::ContainsSubstring("first bad file"));
    REQUIRE_FALSE(probe.timed_out);
    REQUIRE(probe.second_failed);
    REQUIRE(probe.second_settled);
    REQUIRE(probe.first_failed);
    REQUIRE(probe.live_handles == 0);
  }
}

TEST_CASE("Concurrent Iceberg position-delete load prefers file errors over task-start hook errors",
          "[parquet_delete_reader][iceberg][remote]")
{
  delete_fixture f;
  REQUIRE_FALSE(f.connection.Query("SET threads=2")->HasError());
  f.write(100);

  class failing_open_fs final : public delete_remote_fs {
   public:
    using delete_remote_fs::delete_remote_fs;
    duckdb::unique_ptr<duckdb::FileHandle> OpenFile(
      std::string const&, duckdb::FileOpenFlags, duckdb::optional_ptr<duckdb::FileOpener>) override
    {
      file_failed = true;
      throw duckdb::IOException("file open failed");
    }
    std::atomic<bool> file_failed{false};
  };

  auto fs                = duckdb::make_uniq<failing_open_fs>(f.path);
  auto& probe            = *fs;
  probe.expected_context = f.connection.context.get();
  f.db.GetFileSystem().RegisterSubSystem(std::move(fs));
  auto io = sirius::test::make_test_local_ioctx();
  iceberg_delete_discovery discovery;
  discovery.positional_delete_files = {
    "delete-remote://bucket/first.parquet",
    "delete-remote://bucket/second.parquet",
  };

  // First task enters OpenFile and records a file error; the second task's OnTaskStart throws on
  // the executor. The recorded file error must win over the executor error.
  std::atomic<int> starts{0};
  std::atomic<bool> hook_threw{false};
  {
    scoped_task_hook hook(*f.connection.context,
                          "fail-second-start",
                          [&] {
                            if (++starts == 2) {
                              hook_threw = true;
                              throw std::runtime_error("task start hook failed");
                            }
                          },
                          {});
    REQUIRE_THROWS_WITH(load_delete_payload(*f.connection.context, "remote-table", io, discovery),
                        Catch::Matchers::ContainsSubstring("file open failed"));
  }
  REQUIRE(probe.file_failed);
  REQUIRE(hook_threw);

  // When OnTaskStart fails before any file records an error, the executor error still propagates.
  probe.file_failed = false;
  {
    scoped_task_hook hook(*f.connection.context,
                          "fail-all-starts",
                          [&] { throw std::runtime_error("task start hook failed"); },
                          {});
    REQUIRE_THROWS_WITH(load_delete_payload(*f.connection.context, "remote-table", io, discovery),
                        Catch::Matchers::ContainsSubstring("task start hook failed"));
  }
  REQUIRE_FALSE(probe.file_failed);

  // If a file hits EMFILE while another task's OnTaskStart throws, retrying the files serially
  // must not swallow the executor error.
  starts     = 0;
  hook_threw = false;
  class one_shot_emfile_fs final : public delete_remote_fs {
   public:
    using delete_remote_fs::delete_remote_fs;
    duckdb::unique_ptr<duckdb::FileHandle> OpenFile(
      std::string const& path,
      duckdb::FileOpenFlags flags,
      duckdb::optional_ptr<duckdb::FileOpener> opener) override
    {
      if (!failed.exchange(true))
        throw duckdb::IOException({{"errno", std::to_string(EMFILE)}},
                                  "Cannot open file \"%s\": %s",
                                  path,
                                  strerror(EMFILE));
      return delete_remote_fs::OpenFile(path, flags, opener);
    }
    std::atomic<bool> failed{false};
  };
  delete_fixture f2;
  REQUIRE_FALSE(f2.connection.Query("SET threads=2")->HasError());
  f2.write(100);
  auto fs2                      = duckdb::make_uniq<one_shot_emfile_fs>(f2.path);
  auto& emfile_probe            = *fs2;
  emfile_probe.expected_context = f2.connection.context.get();
  f2.db.GetFileSystem().RegisterSubSystem(std::move(fs2));
  {
    scoped_task_hook hook(*f2.connection.context,
                          "emfile-and-start-fail",
                          [&] {
                            if (++starts == 2) {
                              hook_threw = true;
                              throw std::runtime_error("task start hook failed");
                            }
                          },
                          {});
    REQUIRE_THROWS_WITH(load_delete_payload(*f2.connection.context, "remote-table", io, discovery),
                        Catch::Matchers::ContainsSubstring("task start hook failed"));
  }
  REQUIRE(emfile_probe.failed);
  REQUIRE(hook_threw);
  REQUIRE(emfile_probe.live_handles == 0);
}

TEST_CASE("Concurrent Iceberg position-delete load handles descriptor limits and file allowance",
          "[parquet_delete_reader][iceberg][remote]")
{
  delete_fixture f;
  REQUIRE_FALSE(f.connection.Query("SET threads=4")->HasError());
  f.write(1000);
  auto fs                = duckdb::make_uniq<limited_handle_fs>(f.path);
  auto& probe            = *fs;
  probe.expected_context = f.connection.context.get();
  f.db.GetFileSystem().RegisterSubSystem(std::move(fs));
  auto io = sirius::test::make_test_local_ioctx();

  iceberg_delete_discovery discovery;
  for (auto name : {"a", "b", "c", "d"})
    discovery.positional_delete_files.push_back("delete-remote://bucket/" + std::string(name) +
                                                ".parquet");

  // Two handles left: two concurrent footer opens exhaust descriptors when opening scan handles.
  // The load drains and retries serially instead of failing a query the serial reader can run.
  probe.max_handles         = 2;
  probe.collide_first_opens = true;
  auto result = load_delete_payload(*f.connection.context, "remote-table", io, discovery);
  REQUIRE(probe.descriptor_errors > 0);
  REQUIRE(probe.peak_handles <= 2);
  REQUIRE(result->positional_deletes.at("data.parquet").size() == 4000);
  REQUIRE(probe.live_handles == 0);

  // An ordinary missing-file error (ENOENT) is not descriptor exhaustion and is not retried.
  probe.descriptor_errors   = 0;
  probe.missing_opens       = 0;
  probe.collide_first_opens = false;
  probe.missing_suffix      = "missing.parquet";
  iceberg_delete_discovery with_missing;
  with_missing.positional_delete_files = {
    "delete-remote://bucket/missing.parquet",
    "delete-remote://bucket/a.parquet",
  };
  REQUIRE_THROWS_WITH(load_delete_payload(*f.connection.context, "remote-table", io, with_missing),
                      Catch::Matchers::ContainsSubstring("missing.parquet"));
  REQUIRE(probe.missing_opens == 1);
  REQUIRE(probe.live_handles == 0);

  // DuckDB's file-descriptor allowance caps concurrency before opening files ahead: a limit of 8
  // gives a share of 1 file, so 1-row-group files run serially without scheduling executor tasks.
  probe.missing_suffix.clear();
  probe.descriptor_errors = 0;
  probe.peak_handles      = 0;
  REQUIRE_FALSE(f.connection.Query("SET debug_file_descriptor_limit=8")->HasError());
  std::atomic<int> task_starts{0};
  {
    scoped_task_hook hook(*f.connection.context, "count-starts", [&] { ++task_starts; }, {});
    result = load_delete_payload(*f.connection.context, "remote-table", io, discovery);
  }
  REQUIRE(task_starts == 0);
  REQUIRE(probe.descriptor_errors == 0);
  REQUIRE(probe.peak_handles <= 2);
  REQUIRE(result->positional_deletes.at("data.parquet").size() == 4000);
  REQUIRE(probe.live_handles == 0);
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
