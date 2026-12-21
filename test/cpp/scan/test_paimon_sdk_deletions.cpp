// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
// Explicit fixture suite. Set SIRIUS_TEST_DV_ROOT to the directory containing history and groups.
#include "io/path_utils.hpp"
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/paimon/sdk_deletion_vectors.hpp"
#include "op/scan/parquet_materialize.hpp"
#include "op/scan/parquet_metadata.hpp"
#include "scan/paimon_test_inputs.hpp"

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>

#include <catch.hpp>
#include <paimon/defs.h>
#include <paimon/memory/memory_pool.h>
#include <paimon/scan_context.h>
#include <paimon/table/source/split_read_descriptor.h>
#include <paimon/table/source/table_read.h>
#include <paimon/table/source/table_scan.h>
#include <utils/local_ioctx.hpp>
#include <utils/scoped_temp_directory.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <initializer_list>
#include <iostream>
#include <map>
#include <mutex>
#include <semaphore>
#include <sstream>
#include <stdexcept>

namespace {
using descriptor = paimon::SplitReadDescriptor;
template <class T>
T take(paimon::Result<T> value)
{
  if (!value.ok()) throw std::runtime_error(value.status().CodeAsString());
  return std::move(value).value();
}
std::filesystem::path fixture(char const* table)
{
  auto env = std::getenv("SIRIUS_TEST_DV_ROOT");
  if (!env || !std::filesystem::path(env).is_absolute())
    throw std::invalid_argument("Expected SIRIUS_TEST_DV_ROOT");
  return std::filesystem::canonical(std::filesystem::path(env) / table);
}

std::unique_ptr<descriptor> describe(std::string const& root,
                                     int64_t snapshot,
                                     std::shared_ptr<paimon::MemoryPool> pool = {})
{
  sirius::test::load_paimon_modules();
  using namespace paimon;
  std::ifstream in(root + "/schema/schema-0");
  std::ostringstream data;
  data << in.rdbuf();
  auto schema = data.str();
  if (schema.empty()) throw std::runtime_error("missing schema");
  std::map<std::string, std::string> opts{{Options::SCAN_MODE, "from-snapshot-full"},
                                          {Options::SCAN_SNAPSHOT_ID, std::to_string(snapshot)},
                                          {Options::BRANCH, "main"},
                                          {Options::SCAN_MANIFEST_ENTRY_CACHE_MAX_SNAPSHOTS, "0"}};
  ScanContextBuilder scan(root);
  scan.SetTableSchema(schema).SetOptions(opts);
  auto scanner = take(TableScan::Create(take(scan.Finish())));
  auto plan    = take(scanner->CreatePlan());
  if (plan->SnapshotId() != snapshot || plan->Splits().size() != 1)
    throw std::runtime_error("unexpected plan");
  ReadContextBuilder read(root);
  if (pool) read.WithMemoryPool(pool);
  read.SetTableSchema(schema).SetOptions(opts).EnablePrefetch(false).SetReadFieldIds({0, 1});
  return take(descriptor::Describe(*plan, 0, *take(read.Finish())));
}

using namespace sirius::op::scan;
using namespace sirius::op::scan::paimon_parquet;

using rows = std::vector<std::pair<int64_t, int64_t>>;

row_lineage original(std::vector<lineage_domain::file> files,
                     std::vector<lineage_domain::file_run> runs = {})
{
  auto d       = std::make_shared<lineage_domain>();
  d->files     = std::move(files);
  d->file_runs = std::move(runs);
  return row_lineage{row_position_state::identity, std::move(d)};
}

TEST_CASE("Paimon descriptor distinguishes missing decisions from a file with no deletions",
          "[.][dv3073sdk][dv3073sdk_host]")
{
  std::mutex dv_mutex;
  auto missing = describe(fixture("history"), 2);
  REQUIRE(missing->GetRoute() == descriptor::Route::SDK_PLAN);
  auto plan = describe(fixture("history"), 6);
  REQUIRE(plan->GetRoute() == descriptor::Route::RAW);
  auto const& files = plan->Files();
  REQUIRE(files.size() == 3);
  auto a         = files[0].path;
  auto b         = files[1].path;
  auto c         = files[2].path;
  auto positions = original({{a, 4}, {b, 3}, {c, 1}}, {{0, 0, 4}, {1, 0, 3}, {2, 0, 1}});
  CHECK_THROWS_AS(read_sdk_deletions(dv_mutex, nullptr, 0, positions, 1), std::invalid_argument);
  CHECK_THROWS_AS(read_sdk_deletions(dv_mutex, missing.get(), 0, positions, 1),
                  std::invalid_argument);
  CHECK_THROWS_AS(read_sdk_deletions(dv_mutex, plan.get(), 0, positions, 0), std::length_error);
  CHECK_THROWS_AS(read_sdk_deletions(dv_mutex, plan.get(), 1, positions, 1), std::invalid_argument);
  CHECK_THROWS_AS(
    read_sdk_deletions(dv_mutex, plan.get(), 0, original({{a, 4}, {b, 3}, {a, 1}}), 1),
    std::invalid_argument);
  CHECK_THROWS_AS(read_sdk_deletions(dv_mutex, plan.get(), 0, original({{a, 3}}), 1),
                  std::invalid_argument);
  std::stop_source stop;
  stop.request_stop();
  CHECK_THROWS_AS(read_sdk_deletions(dv_mutex, plan.get(), 0, positions, 1, stop.get_token()),
                  sirius::query_interrupted);
  auto last = original({{c, 1}}, {{0, 0, 1}});
  auto none = read_sdk_deletions(dv_mutex, plan.get(), 2, last, 0);
  REQUIRE(none.size() == 1);
  CHECK(std::holds_alternative<no_deletions>(none[0].mask));
  CHECK(measure_deletion_masks(last, 1, none).device == 0);
  auto masks = read_sdk_deletions(dv_mutex, plan.get(), 0, positions, 1);
  plan.reset();
  REQUIRE(masks.size() == 3);
  CHECK(std::get<std::vector<uint8_t>>(masks[0].mask) == std::vector<uint8_t>{15});
  CHECK(std::holds_alternative<no_deletions>(masks[1].mask));
  CHECK(std::holds_alternative<no_deletions>(masks[2].mask));
  CHECK(measure_deletion_masks(positions, 8, masks).device == 1 + 16 * 3 + 8);
}

struct dv_test_pool final : paimon::MemoryPool {
  std::unique_ptr<paimon::MemoryPool> inner = paimon::GetMemoryPool();
  std::exception_ptr failure;
  std::binary_semaphore entered{0}, resume{0};
  bool pause_alloc{}, pause_free{}, timed_out{};
  void pause_once(bool& enabled)
  {
    if (!enabled) return;
    enabled = false;
    entered.release();
    timed_out = !resume.try_acquire_for(std::chrono::seconds(5));
  }
  void* Malloc(uint64_t n, uint64_t alignment) override
  {
    pause_once(pause_alloc);
    if (failure) std::rethrow_exception(failure);
    return inner->Malloc(n, alignment);
  }
  void* Realloc(void* ptr, size_t old, size_t n, uint64_t alignment) override
  {
    return inner->Realloc(ptr, old, n, alignment);
  }
  void Free(void* ptr, uint64_t n) override
  {
    pause_once(pause_free);
    inner->Free(ptr, n);
  }
  uint64_t CurrentUsage() const override { return inner->CurrentUsage(); }
  uint64_t MaxMemoryUsage() const override { return inner->MaxMemoryUsage(); }
};

TEST_CASE("Paimon packed DV checks all descriptors before reading and restarts file positions",
          "[.][dv3073sdk][dv3073sdk_host]")
{
  // Feed two real RAW descriptors to the mask reader. The scan planner owns
  // same-snapshot admission. These fixtures have different masks for row 0.
  auto pool = std::make_shared<dv_test_pool>();
  auto a    = describe(fixture("history"), 4, pool);
  auto b    = describe(fixture("groups"), 4, pool);
  REQUIRE(a->Files().size() == 2);
  REQUIRE(b->Files().size() == 2);
  std::vector<descriptor const*> splits{a.get(), b.get()};
  std::vector<lineage_domain::file> files{{a->Files()[0].path, 4},
                                          {a->Files()[1].path, 3},
                                          {b->Files()[0].path, 12000},
                                          {b->Files()[1].path, 6}};
  std::vector<lineage_domain::file_run> runs{{0, 0, 4}, {1, 0, 3}, {2, 0, 12000}, {3, 0, 6}};
  auto positions = original(files, runs);
  std::mutex mutex;
  auto load = [&](std::size_t bytes) {
    return read_sdk_deletions(mutex, splits, positions, bytes);
  };
  // Any premature index read fails with bad_alloc, even for a bad last file.
  pool->failure = std::make_exception_ptr(std::bad_alloc{});
  CHECK_THROWS_AS(load(1501), std::bad_alloc);
  CHECK_THROWS_AS(load(1500), std::length_error);
  auto missing = describe(fixture("history"), 2);
  splits[1]    = missing.get();
  CHECK_THROWS_AS(load(1501), std::invalid_argument);
  splits[1] = nullptr;
  CHECK_THROWS_AS(load(1501), std::invalid_argument);
  splits[1] = a.get();
  CHECK_THROWS_AS(load(1501), std::invalid_argument);
  splits = {b.get(), a.get()};
  CHECK_THROWS_AS(load(1501), std::invalid_argument);
  splits = {a.get()};
  CHECK_THROWS_AS(load(1501), std::invalid_argument);
  splits.push_back(b.get());
  auto reject = [&](row_lineage const& bad) {
    CHECK_THROWS_AS(read_sdk_deletions(mutex, splits, bad, 1501), std::invalid_argument);
  };
  reject(original({files[0], files[1], files[2]}, {runs[0], runs[1], runs[2]}));
  reject(original(files, {runs[0], runs[1], {2, 1, 11999}, runs[3]}));
  reject(original(files, {runs[0], runs[1], runs[3], runs[2]}));
  auto wrong = files;
  // Preserve the bucket, basename and row count but change the partition prefix.
  auto const last       = std::filesystem::path(files.back().identity);
  auto const bucket     = last.parent_path();
  wrong.back().identity = bucket.parent_path() / "p=20" / bucket.filename() / last.filename();
  reject(original(wrong, runs));
  wrong = files;
  wrong.back().identity += ".other";
  reject(original(wrong, runs));
  pool->failure = nullptr;

  // Stop between the two actual reads. No partial result may escape, and
  // a fresh call on the same descriptors must restart at SDK file zero.
  struct cancel_after_first {
    std::stop_source stop;
    int reads{};
    void lock() { ++reads; }
    void unlock() { stop.request_stop(); }
  } cancel;
  auto const baseline = pool->CurrentUsage();
  CHECK_THROWS_AS(read_sdk_deletions(cancel, splits, positions, 1501, cancel.stop.get_token()),
                  sirius::query_interrupted);
  CHECK(cancel.reads == 1);
  CHECK(pool->CurrentUsage() == baseline);
  auto masks = load(1501);
  REQUIRE(masks.size() == 4);
  CHECK(std::get<std::vector<uint8_t>>(masks[0].mask) == std::vector<uint8_t>{15});
  CHECK(std::holds_alternative<no_deletions>(masks[1].mask));
  CHECK(std::get<std::vector<uint8_t>>(masks[2].mask).at(0) == 2);
  CHECK(std::holds_alternative<no_deletions>(masks[3].mask));
  auto charge = measure_deletion_masks(positions, 12013, masks);
  CHECK(charge.host == 1501);
  CHECK(charge.device == 1501 + 4 * 16 + 12013);

  // A shortened pack ends at a descriptor boundary. Resume with the next
  // complete descriptor, matching the existing single-split call byte for byte.
  for (std::size_t i = 0; i < splits.size(); ++i) {
    auto const off = 2 * i;
    auto part      = original({files[off], files[off + 1]},
                              {{0, 0, files[off].rows}, {1, 0, files[off + 1].rows}});
    auto alone     = read_sdk_deletions(mutex, splits[i], 0, part, 1501);
    auto one       = read_sdk_deletions(mutex, std::span{splits}.subspan(i, 1), part, 1501);
    REQUIRE(one.size() == 2);
    REQUIRE(alone.size() == 2);
    CHECK(std::get<std::vector<uint8_t>>(one[0].mask) ==
          std::get<std::vector<uint8_t>>(alone[0].mask));
    CHECK(std::get<std::vector<uint8_t>>(one[0].mask) ==
          std::get<std::vector<uint8_t>>(masks[off].mask));
    CHECK(std::holds_alternative<no_deletions>(one[1].mask));
  }
}

// Signal actual contention inside lock(), after the last preflight stop check.
struct observed_lock {
  std::mutex& mutex;
  std::binary_semaphore waiting{0};
  void lock()
  {
    if (mutex.try_lock()) return;
    waiting.release();
    mutex.lock();
  }
  void unlock() { mutex.unlock(); }
};

TEST_CASE("Paimon DV protects shared pool reads and frees while later unmasked files finish",
          "[.][dv3073sdk][dv3073sdk_host]")
{
  std::mutex dv_mutex;
  auto pool = std::make_shared<dv_test_pool>();
  auto plan = describe(fixture("history"), 4, pool);
  REQUIRE(plan->GetRoute() == descriptor::Route::RAW);
  REQUIRE(plan->Files().size() == 2);
  auto first = original({{plan->Files()[0].path, 4}}, {{0, 0, 4}});
  auto last  = original({{plan->Files()[1].path, 3}}, {{0, 0, 3}});
  // A different descriptor can still share the same planning pool.
  auto other = describe(fixture("groups"), 4, pool);
  REQUIRE(other->GetRoute() == descriptor::Route::RAW);
  REQUIRE_FALSE(other->Files().empty());
  auto pruned      = original({{other->Files()[0].path, 12000}}, {{0, 4086, 454}});
  auto independent = describe(fixture("groups"), 4, std::make_shared<dv_test_pool>());
  REQUIRE(independent->GetRoute() == descriptor::Route::RAW);
  std::mutex independent_mutex;
  auto baseline = pool->CurrentUsage();

  for (bool allocating : {true, false}) {
    CAPTURE(allocating);
    pool->pause_alloc = allocating;
    pool->pause_free  = !allocating;
    std::stop_source stop;
    auto pending = std::async(std::launch::async, [&] {
      return read_sdk_deletions(dv_mutex, plan.get(), 0, first, 1, stop.get_token());
    });
    REQUIRE(pool->entered.try_acquire_for(std::chrono::seconds(5)));
    // The other descriptor needs the same lock, but the unmasked tail does not.
    observed_lock contender{dv_mutex};
    auto competing = std::async(std::launch::async, [&] {
      return read_sdk_deletions(contender, other.get(), 0, pruned, 1500);
    });
    REQUIRE(contender.waiting.try_acquire_for(std::chrono::seconds(5)));
    // The same index on an independent local filesystem and pool can finish first.
    auto parallel = read_sdk_deletions(independent_mutex, independent.get(), 0, pruned, 1500);
    auto later    = read_sdk_deletions(dv_mutex, plan.get(), 1, last, 0);
    stop.request_stop();
    pool->resume.release();
    CHECK_THROWS_AS(pending.get(), sirius::query_interrupted);
    auto loaded = competing.get();
    REQUIRE_FALSE(pool->timed_out);
    REQUIRE(loaded.size() == 1);
    REQUIRE(parallel.size() == 1);
    CHECK(std::get<std::vector<uint8_t>>(parallel.front().mask) ==
          std::get<std::vector<uint8_t>>(loaded.front().mask));
    CHECK(loaded.front().source == pruned.domain()->files.front());
    CHECK(measure_deletion_masks(pruned, 454, loaded).device == 58 + 16 + 454);
    REQUIRE(later.size() == 1);
    CHECK(later.front().source == last.domain()->files.front());
    CHECK(std::holds_alternative<no_deletions>(later.front().mask));
    CHECK(pool->CurrentUsage() == baseline);
    auto retry = read_sdk_deletions(dv_mutex, plan.get(), 0, first, 1);
    REQUIRE(retry.size() == 1);
    CHECK(std::get<std::vector<uint8_t>>(retry.front().mask) == std::vector<uint8_t>{15});
  }
}

TEST_CASE("Paimon DV cancellation at a contended owner lock prevents SDK allocation",
          "[.][dv3073sdk][dv3073sdk_host]")
{
  std::mutex mutex;
  observed_lock owner{mutex};
  auto pool = std::make_shared<dv_test_pool>();
  auto plan = describe(fixture("history"), 4, pool);
  REQUIRE(plan->GetRoute() == descriptor::Route::RAW);
  REQUIRE_FALSE(plan->Files().empty());
  auto positions = original({{plan->Files().front().path, 4}}, {{0, 0, 4}});
  pool->failure  = std::make_exception_ptr(std::bad_alloc{});
  std::stop_source stop;
  std::unique_lock held(mutex);
  auto pending = std::async(std::launch::async, [&] {
    return read_sdk_deletions(owner, plan.get(), 0, positions, 1, stop.get_token());
  });
  auto waiting = owner.waiting.try_acquire_for(std::chrono::seconds(5));
  stop.request_stop();
  held.unlock();
  REQUIRE(waiting);
  CHECK_THROWS_AS(pending.get(), sirius::query_interrupted);
  CHECK_THROWS_AS(read_sdk_deletions(owner, plan.get(), 0, positions, 1), std::bad_alloc);
}

TEST_CASE("Paimon DV distinguishes the planning pool limit from allocator failure",
          "[.][dv3073sdk][dv3073sdk_host]")
{
  std::mutex dv_mutex;
  auto pool = std::make_shared<dv_test_pool>();
  auto plan = describe(fixture("history"), 4, pool);
  REQUIRE(plan->GetRoute() == descriptor::Route::RAW);
  REQUIRE_FALSE(plan->Files().empty());
  auto positions = original({{plan->Files().front().path, 4}}, {{0, 0, 4}});
  auto load      = [&] { return read_sdk_deletions(dv_mutex, plan.get(), 0, positions, 1); };
  auto baseline  = pool->CurrentUsage();
  pool->failure  = std::make_exception_ptr(paimon_pool_exhausted{});
  CHECK_THROWS_AS(load(), std::length_error);
  CHECK(pool->CurrentUsage() == baseline);
  pool->failure = std::make_exception_ptr(std::bad_alloc{});
  CHECK_THROWS_AS(load(), std::bad_alloc);
  CHECK(pool->CurrentUsage() == baseline);
  pool->failure = nullptr;
  auto masks    = load();
  REQUIRE(masks.size() == 1);
  CHECK(std::get<std::vector<uint8_t>>(masks.front().mask) == std::vector<uint8_t>{15});
}

TEST_CASE("Paimon descriptor rejects a missing referenced index without exposing its path",
          "[.][dv3073sdk][dv3073sdk_host]")
{
  std::mutex dv_mutex;
  sirius::test::scoped_temp_directory temp;
  auto path = std::filesystem::path(temp.directory) / "private-table";
  std::filesystem::copy(fixture("history"), path, std::filesystem::copy_options::recursive);
  auto d = describe(path, 4);
  REQUIRE(d->GetRoute() == descriptor::Route::RAW);
  REQUIRE(d->Files().size() == 2);
  auto const& file = d->Files().front();
  REQUIRE(file.deletion);
  auto positions = original({{file.path, 4}}, {{0, 0, 4}});
  auto index     = std::filesystem::path(file.deletion->path);
  REQUIRE(index.parent_path() == path / "index");
  auto parked = index;
  parked += ".parked";
  std::filesystem::rename(index, parked);
  // The invalid second file must be rejected before any read of the missing first index.
  auto wrong = original({{file.path, 4}, {file.path, 3}}, {{0, 0, 4}, {1, 0, 3}});
  CHECK_THROWS_AS(read_sdk_deletions(dv_mutex, d.get(), 0, wrong, 1), std::invalid_argument);
  try {
    (void)read_sdk_deletions(dv_mutex, d.get(), 0, positions, 1);
    FAIL("missing DV index became visible");
  } catch (std::runtime_error const& error) {
    auto const msg = std::string_view(error.what());
    CHECK(msg.starts_with("Paimon DV read failed"));
    CHECK(msg.find("private-table") == std::string_view::npos);
  }
  // This pinned history index encodes a single Roaring32 run [0, 4).
  // Replace only the run container and its CRC32 in a private copy. A stale
  // checksum would exercise the CRC guard instead of the intended checks.
  auto reject = [&](std::array<unsigned char, 12> tail, std::string_view reason) {
    std::filesystem::copy_file(parked, index);
    REQUIRE(std::filesystem::file_size(index) == 28);
    std::ofstream out(index, std::ios::binary | std::ios::in | std::ios::out);
    out.seekp(16);
    out.write(reinterpret_cast<char const*>(tail.data()), tail.size());
    out.close();
    REQUIRE(out.good());
    auto bad = d->ReadDeletionVector(0);
    REQUIRE_FALSE(bad.ok());
    CHECK(bad.status().message().find(reason) != std::string::npos);
    CHECK_THROWS_AS(read_sdk_deletions(dv_mutex, d.get(), 0, positions, 1), std::runtime_error);
    std::filesystem::remove(index);
  };
  // [1, 5) contains the first position outside this four-row file.
  reject({3, 0, 1, 0, 1, 0, 3, 0, 0x70, 0xdd, 0x69, 0xae}, "invalid deletion vector position");
  // [0, 3) is in bounds but disagrees with the declared cardinality of four.
  reject({2, 0, 1, 0, 0, 0, 2, 0, 0x1d, 0xd0, 0x3f, 0x14}, "deletion vector cardinality mismatch");
  std::filesystem::rename(parked, index);
  auto recovered = read_sdk_deletions(dv_mutex, d.get(), 0, positions, 1);
  REQUIRE(recovered.size() == 1);
  CHECK(std::get<std::vector<uint8_t>>(recovered[0].mask) == std::vector<uint8_t>{15});
}

TEST_CASE("Paimon descriptor retains original bitmap coordinates across nonadjacent groups",
          "[.][dv3073sdk][dv3073sdk_host]")
{
  std::mutex dv_mutex;
  auto d = describe(fixture("groups"), 4);
  REQUIRE(d->GetRoute() == descriptor::Route::RAW);
  REQUIRE(d->Files().size() == 2);
  auto pos =
    original({{d->Files().front().path, 12000}}, {{0, 1816, 454}, {0, 4086, 454}, {0, 11804, 196}});
  CHECK_THROWS_AS(read_sdk_deletions(dv_mutex, d.get(), 0, pos, 1499), std::length_error);
  auto masks = read_sdk_deletions(dv_mutex, d.get(), 0, pos, 1500);
  REQUIRE(masks.size() == 1);
  std::vector<uint8_t> expected(1500);
  for (auto index : {1, 2099, 2299, 4400, 7799, 10999})
    expected[index / 8] |= uint8_t(1u << (index % 8));
  CHECK(std::get<std::vector<uint8_t>>(masks[0].mask) == expected);
  auto charge = measure_deletion_masks(pos, 1104, masks);
  CHECK(charge.host == 1500);
  // The two active windows occupy file bytes [227,284) and [510,568).
  CHECK(charge.device == 57 + 58 + 16 * 3 + 1104);
  d.reset();
  auto batch = [&](int64_t first, int32_t count) {
    auto one = original({masks.front().source}, {{0, first, count}});
    return measure_deletion_masks(one, count, masks).device;
  };
  CHECK(batch(1816, 454) == 57 + 16 + 454);
  CHECK(batch(4086, 454) == 58 + 16 + 454);
  CHECK(batch(11804, 196) == 0);
  CHECK(batch(2099, 1) == 1 + 16 + 1);
  CHECK(batch(2100, 1) == 0);
  CHECK_THROWS_AS(batch(11999, 2), std::invalid_argument);
}

rows read_rows(cudf::table_view table, ::cuda::stream_ref stream)
{
  REQUIRE(table.num_columns() == 2);
  std::array<std::vector<int64_t>, 2> values;
  for (int col = 0; col < 2; ++col) {
    auto view = table.column(col);
    REQUIRE(view.type().id() == cudf::type_id::INT64);
    REQUIRE(view.null_count() == 0);
    if (table.num_rows() == 0) continue;
    values[col].resize(table.num_rows());
    REQUIRE(cudaMemcpyAsync(values[col].data(),
                            view.data<int64_t>(),
                            values[col].size() * sizeof(int64_t),
                            cudaMemcpyDeviceToHost,
                            stream.get()) == cudaSuccess);
    REQUIRE(cudaStreamSynchronize(stream.get()) == cudaSuccess);
  }
  rows out;
  for (int i = 0; i < table.num_rows(); ++i)
    out.emplace_back(values[0][i], values[1][i]);
  return out;
}

TEST_CASE("Paimon descriptor filters decoded Paimon files at snapshots four six and four",
          "[.][dv3073sdk][dv3073sdk_device]")
{
  std::mutex dv_mutex;
  rows const stale{{2, 78002}, {6789, 102727}, {186789, 134707}, {3552389, 93106}};
  rows const updates{{6789, 102728}, {186789, 134708}, {3552389, 93107}};
  rows inserted = updates;
  inserted.emplace_back(2, 78007);

  rmm::cuda_stream stream;
  rmm::mr::limiting_resource_adaptor cap{
    cuda::mr::any_resource<cuda::mr::device_accessible>{cudf::get_current_device_resource_ref()},
    128ULL << 20};
  rmm::device_async_resource_ref mr{cap};
  auto ctx = sirius::test::make_test_local_ioctx();
  struct decoded {
    std::vector<parquet_source> sources;
    std::unique_ptr<cudf::table> table;
  };
  std::weak_ptr<decoded> pending;
  auto options = cudf::io::parquet_reader_options::builder().use_pandas_metadata(false).build();
  options.set_column_names({"o_orderkey", "o_custkey"});

  auto run = [&](std::initializer_list<char const*> names,
                 int snapshot,
                 std::initializer_list<size_t> first_file_groups,
                 rows const& raw,
                 rows const& expected,
                 deletion_mask_bytes exact) {
    bool const single = first_file_groups.size() != 0;
    std::vector<std::unique_ptr<descriptor>> plans;
    std::vector<descriptor const*> splits;
    auto batch  = std::make_shared<decoded>();
    pending     = batch;
    auto domain = std::make_shared<lineage_domain>();
    for (auto name : names) {
      auto& plan = plans.emplace_back(describe(fixture(name), snapshot));
      REQUIRE(plan->GetRoute() == descriptor::Route::RAW);
      REQUIRE(plan->Files().size() == (snapshot == 4 ? 2u : 3u));
      splits.push_back(plan.get());
      for (auto const& file : plan->Files()) {
        auto const& path = file.path;
        auto& src        = batch->sources.emplace_back();
        src.datasource =
          sirius::io::open_datasource(ctx, path, cucascade::io::open_hint::parquet_footer_probe);
        REQUIRE(src.datasource);
        auto proof = resolve_parquet_metadata_with_identity(*src.datasource, 3073, path, options);
        REQUIRE(proof.identity == src.datasource->get_io_object().identity_cache_key());
        src.metadata = proof.artifact->file_metadata();

        REQUIRE(src.metadata->num_rows == file.row_count);
        auto const& groups = src.metadata->row_groups;
        REQUIRE(groups.size() == (file.row_count == 12000 ? 27u : 1u));
        int64_t offset = 0;
        for (size_t j = 0; j < groups.size(); ++j) {
          auto n = groups[j].num_rows;
          if (!single || std::find(first_file_groups.begin(), first_file_groups.end(), j) !=
                           first_file_groups.end()) {
            src.row_group_indices.push_back(static_cast<cudf::size_type>(j));
            // Pruned component checks need the original row offset of each selected group.
            if (single) domain->file_runs.push_back({domain->files.size(), offset, n});
          }
          offset += n;
        }
        REQUIRE(offset == file.row_count);
        // The native DV decoder reads every row group in physical order.
        if (!single) domain->file_runs.push_back({domain->files.size(), 0, offset});
        domain->files.push_back({path, offset});
        if (single) break;
      }
    }
    row_lineage positions{row_position_state::identity, std::move(domain)};
    auto masks = splits.size() == 1
                   ? read_sdk_deletions(dv_mutex, splits.front(), 0, positions, exact.host)
                   : read_sdk_deletions(dv_mutex, splits, positions, exact.host);
    plans.clear();
    require_same_parquet_schema(batch->sources);
    auto fail   = detail::prepare_unjoined_failure();
    auto holder = std::make_unique<std::shared_ptr<decoded>>(std::move(batch));
    try {
      (*holder)->table = materialize_parquet((*holder)->sources, options, {}, stream, mr);
    } catch (...) {
      detail::retire_reads(holder, stream, fail);
      throw;
    }
    detail::retire_reads(holder, stream, fail);
    REQUIRE((*holder)->table);
    auto view = (*holder)->table->view();

    REQUIRE(read_rows(view, stream) == raw);
    auto charge = measure_deletion_masks(positions, view.num_rows(), masks);
    REQUIRE(charge.host == exact.host);
    REQUIRE(charge.device == exact.device);
    auto result = apply_deletion_vectors(
      owning_table_view{std::move(*holder), view}, positions, std::move(masks), exact, stream, mr);
    REQUIRE(pending.expired() == (exact.device != 0));
    REQUIRE(read_rows(result.view(), stream) == expected);
    std::cout << "DV " << (names.size() == 1 ? *names.begin() : "packed") << " " << snapshot
              << " decoded " << raw.size() << " visible " << expected.size() << '\n';
  };
  auto released = [&] {
    REQUIRE(pending.expired());
    stream.synchronize();
    REQUIRE(cap.get_allocated_bytes() == 0);
  };
  for (int snapshot : {4, 6, 4}) {
    auto const& live = snapshot == 4 ? updates : inserted;
    rows raw         = stale;
    raw.insert(raw.end(), live.begin(), live.end());
    run({"history"}, snapshot, {}, raw, live, {1, snapshot == 4 ? 40u : 57u});
    released();
  }
  run({"history"}, 4, {0}, stale, {}, {1, 1 + 16 + 4});
  released();
  // Mix a 27-group base with an unmasked update file. Position 1 is deleted
  // only in the base. The second file must restart at its own physical row 0.
  rows all, kept_all;
  constexpr std::array changed{2, 2100, 2300, 4401, 7800, 11000};
  for (int key = 1; key <= 12000; ++key) {
    all.emplace_back(key, 70000 + key);
    if (std::find(changed.begin(), changed.end(), key) == changed.end())
      kept_all.push_back(all.back());
  }
  for (int key : changed) {
    all.emplace_back(key, 90000 + key);
    kept_all.push_back(all.back());
  }
  run({"groups"}, 4, {}, all, kept_all, {1500, 1500 + 2 * 16 + 12006});
  released();
  // Exercise the same device call on two independent descriptors. The
  // fully masked first file and unmasked update both precede another DV.
  rows packed = stale;
  packed.insert(packed.end(), updates.begin(), updates.end());
  packed.insert(packed.end(), all.begin(), all.end());
  rows survivors = updates;
  survivors.insert(survivors.end(), kept_all.begin(), kept_all.end());
  run({"history", "groups"}, 4, {}, packed, survivors, {1501, 1501 + 4 * 16 + 12013});
  released();
  rows raw, visible;
  struct group_case {
    size_t group;
    int start;
    int count;
    size_t bytes;
  };
  for (auto [group, start, count, bytes] : {group_case{4, 1816, 454, 527},
                                            group_case{9, 4086, 454, 528},
                                            group_case{26, 11804, 196, 0}}) {
    rows part, kept;
    for (int i = start; i < start + count; ++i) {
      part.emplace_back(i + 1, 70001 + i);
      if (i != 2099 && i != 4400) kept.push_back(part.back());
    }
    run({"groups"}, 4, {group}, part, kept, {1500, bytes});
    released();
    raw.insert(raw.end(), part.begin(), part.end());
    visible.insert(visible.end(), kept.begin(), kept.end());
  }
  run({"groups"}, 4, {4, 9, 26}, raw, visible, {1500, 1267});
  released();
}
}  // namespace
