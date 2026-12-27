// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
// Explicit fixture suite. Set SIRIUS_TEST_DV_ROOT to the directory containing history and groups.
#include "io/path_utils.hpp"
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/paimon/dv_index_stream.hpp"
#include "op/scan/paimon/sdk_deletion_vectors.hpp"
#include "op/scan/parquet_materialize.hpp"
#include "op/scan/parquet_metadata.hpp"
#include "scan/paimon_test_inputs.hpp"

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>

#include <catch.hpp>
#include <paimon/defs.h>
#include <paimon/io/byte_array_input_stream.h>
#include <paimon/memory/memory_pool.h>
#include <paimon/scan_context.h>
#include <paimon/table/source/split_read_descriptor.h>
#include <paimon/table/source/table_read.h>
#include <paimon/table/source/table_scan.h>
#include <utils/local_ioctx.hpp>
#include <utils/scoped_temp_directory.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <future>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <semaphore>
#include <shared_mutex>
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

std::shared_ptr<descriptor const> describe(std::string const& root,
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
  if (pool) scan.WithMemoryPool(pool);
  scan.SetTableSchema(schema).SetOptions(opts);
  auto scanner = take(TableScan::Create(take(scan.Finish())));
  auto plan    = take(scanner->CreatePlan());
  if (plan->SnapshotId() != snapshot || plan->Splits().size() != 1)
    throw std::runtime_error("unexpected plan");
  ReadContextBuilder read(root);
  if (pool) read.WithMemoryPool(pool);
  read.SetTableSchema(schema).SetOptions(opts).EnablePrefetch(false).SetReadFieldIds({0, 1});
  auto builder = take(SplitReadDescriptorBuilder::Create(take(read.Finish())));
  if (!builder) throw std::runtime_error("Missing Paimon descriptor builder");
  return std::make_shared<descriptor>(
    take(builder->Build(plan->Splits().front(), FileReaderCapabilities{})));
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

void check_completed_selection(dv::read_timing const& t)
{
  CHECK(t.begin_ns > 0);
  CHECK(t.begin_ns <= t.read_ns);
  CHECK(t.read_ns <= t.bitmap_ns);
  CHECK(t.bitmap_ns <= t.release_ns);
  CHECK(t.release_ns <= t.end_ns);
}

TEST_CASE("Paimon descriptor distinguishes missing decisions from a file with no deletions",
          "[.][dv3073sdk][dv3073sdk_host]")
{
  auto missing = describe(fixture("history"), 2);
  // The older snapshot predates the first deletion index. Its explicit
  // ALL selection cannot satisfy the later snapshot's three-file domain.
  REQUIRE(missing->GetReadType() == descriptor::ReadType::RAW_FILE);
  REQUIRE(missing->Files().size() == 1);
  auto all = take(missing->Files().front().ReadRowSelection());
  CHECK(all.type == paimon::RowSelection::Type::ALL);
  CHECK_FALSE(all.bitmap.has_value());
  auto plan = describe(fixture("history"), 6);
  REQUIRE(plan->GetReadType() == descriptor::ReadType::RAW_FILE);
  auto const& files = plan->Files();
  REQUIRE(files.size() == 3);
  auto a         = files[0].FileMeta().file_path;
  auto b         = files[1].FileMeta().file_path;
  auto c         = files[2].FileMeta().file_path;
  auto positions = original({{a, 4}, {b, 3}, {c, 1}}, {{0, 0, 4}, {1, 0, 3}, {2, 0, 1}});
  CHECK_THROWS_AS(read_sdk_deletions(nullptr, 0, positions, 1), std::invalid_argument);
  CHECK_THROWS_AS(read_sdk_deletions(missing.get(), 0, positions, 1), std::invalid_argument);
  CHECK_THROWS_AS(read_sdk_deletions(plan.get(), 0, positions, 0), std::length_error);
  CHECK_THROWS_AS(read_sdk_deletions(plan.get(), 1, positions, 1), std::invalid_argument);
  CHECK_THROWS_AS(read_sdk_deletions(plan.get(), 0, original({{a, 4}, {b, 3}, {a, 1}}), 1),
                  std::invalid_argument);
  CHECK_THROWS_AS(read_sdk_deletions(plan.get(), 0, original({{a, 3}}), 1), std::invalid_argument);
  auto last = original({{c, 1}}, {{0, 0, 1}});
  std::array<dv::read_timing, 1> timing{};
  auto none = read_sdk_deletions(plan.get(), 2, last, 0, {}, timing);
  check_completed_selection(timing.front());
  // Reusing the same storage after a pre-cancel must not report the prior call.
  std::stop_source stop;
  stop.request_stop();
  CHECK_THROWS_AS(read_sdk_deletions(plan.get(), 2, last, 0, stop.get_token(), timing),
                  sirius::query_interrupted);
  CHECK(timing.front().begin_ns == 0);
  CHECK(timing.front().read_ns == 0);
  CHECK(timing.front().bitmap_ns == 0);
  CHECK(timing.front().release_ns == 0);
  CHECK(timing.front().end_ns == 0);
  REQUIRE(none.size() == 1);
  CHECK(std::holds_alternative<no_deletions>(none[0].mask));
  CHECK(measure_deletion_masks(last, 1, none).host == 0);
  CHECK(measure_deletion_masks(last, 1, none).device == 0);
  auto masks = read_sdk_deletions(plan.get(), 0, positions, 1);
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
  std::condition_variable refused;
  size_t refusals{};
  std::atomic<bool> pause_alloc{}, pause_free{};
  std::atomic<bool> timed_out{false};
  mutable std::mutex mutex;
  uint64_t limit = std::numeric_limits<uint64_t>::max();
  uint64_t peak{};
  void pause_once(std::atomic<bool>& enabled)
  {
    if (!enabled.exchange(false)) return;
    entered.release();
    if (!resume.try_acquire_for(std::chrono::seconds(5))) timed_out.store(true);
  }
  void* Malloc(uint64_t n, uint64_t alignment) override
  {
    pause_once(pause_alloc);
    std::lock_guard guard(mutex);
    if (failure) std::rethrow_exception(failure);
    auto const used = inner->CurrentUsage();
    if (used > limit || n > limit - used) {
      ++refusals;
      refused.notify_one();
      throw paimon_pool_exhausted{};
    }
    auto ptr = inner->Malloc(n, alignment);
    peak     = std::max(peak, inner->CurrentUsage());
    return ptr;
  }
  void* Realloc(void* ptr, size_t old, size_t n, uint64_t alignment) override
  {
    pause_once(pause_alloc);
    std::lock_guard guard(mutex);
    if (failure) std::rethrow_exception(failure);
    auto const used = inner->CurrentUsage();
    if (used > limit || uint64_t(n) > limit - used) {
      ++refusals;
      refused.notify_one();
      throw paimon_pool_exhausted{};
    }
    auto next = inner->Malloc(n, alignment);
    peak      = std::max(peak, inner->CurrentUsage());
    if (ptr) {
      if (n && old) std::memcpy(next, ptr, std::min(old, n));
      inner->Free(ptr, old);
    }
    return next;
  }
  void Free(void* ptr, uint64_t n) override
  {
    if (!ptr) return;
    pause_once(pause_free);
    std::lock_guard guard(mutex);
    inner->Free(ptr, n);
  }
  uint64_t CurrentUsage() const override
  {
    std::lock_guard guard(mutex);
    return inner->CurrentUsage();
  }
  uint64_t MaxMemoryUsage() const override
  {
    std::lock_guard guard(mutex);
    return inner->MaxMemoryUsage();
  }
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
  std::vector<lineage_domain::file> files{{a->Files()[0].FileMeta().file_path, 4},
                                          {a->Files()[1].FileMeta().file_path, 3},
                                          {b->Files()[0].FileMeta().file_path, 12000},
                                          {b->Files()[1].FileMeta().file_path, 6}};
  std::vector<lineage_domain::file_run> runs{{0, 0, 4}, {1, 0, 3}, {2, 0, 12000}, {3, 0, 6}};
  auto positions = original(files, runs);
  auto load      = [&](std::size_t bytes) { return read_sdk_deletions(splits, positions, bytes); };
  // Any premature index read fails with bad_alloc, even for a bad last file.
  std::shared_mutex gate;
  pool->failure = std::make_exception_ptr(std::bad_alloc{});
  CHECK_THROWS_AS(read_sdk_deletions(splits, positions, 1501, {}, {}, &gate), std::bad_alloc);
  CHECK_THROWS_AS(load(1501), std::bad_alloc);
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
    CHECK_THROWS_AS(read_sdk_deletions(splits, bad, 1501), std::invalid_argument);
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

  // Cancel inside the first SDK read. No second read or partial pack may escape.
  std::stop_source stop;
  std::array<dv::read_timing, 4> times{};
  times[2].read_ns    = 1;  // Reused storage must be cleared even for unvisited files.
  auto const baseline = pool->CurrentUsage();
  pool->pause_free    = true;
  auto pending        = std::async(std::launch::async, [&] {
    return read_sdk_deletions(splits, positions, 1501, stop.get_token(), times);
  });
  REQUIRE(pool->entered.try_acquire_for(std::chrono::seconds(5)));
  stop.request_stop();
  pool->resume.release();
  CHECK_THROWS_AS(pending.get(), sirius::query_interrupted);
  CHECK_FALSE(pool->timed_out);
  CHECK(times[0].read_ns > 0);
  CHECK(times[0].end_ns == 0);
  for (auto const& later : std::span{times}.subspan(1))
    CHECK(later.read_ns == 0);
  CHECK(pool->CurrentUsage() == baseline);
  CHECK_THROWS_AS(load(1500), std::length_error);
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
    auto alone     = read_sdk_deletions(splits[i], 0, part, 1501);
    auto one       = read_sdk_deletions(std::span{splits}.subspan(i, 1), part, 1501);
    REQUIRE(one.size() == 2);
    REQUIRE(alone.size() == 2);
    CHECK(std::get<std::vector<uint8_t>>(one[0].mask) ==
          std::get<std::vector<uint8_t>>(alone[0].mask));
    CHECK(std::get<std::vector<uint8_t>>(one[0].mask) ==
          std::get<std::vector<uint8_t>>(masks[off].mask));
    CHECK(std::holds_alternative<no_deletions>(one[1].mask));
  }
}

TEST_CASE("Paimon shared DV reads overlap allocation and release without mixing file positions",
          "[.][dv3073sdk][dv3073sdk_host]")
{
  auto pool  = std::make_shared<dv_test_pool>();
  auto plan  = describe(fixture("history"), 4, pool);
  auto other = describe(fixture("groups"), 4, pool);
  REQUIRE(plan->Files().size() == 2);
  REQUIRE(other->Files().size() == 2);
  auto first    = original({{plan->Files()[0].FileMeta().file_path, 4}}, {{0, 0, 4}});
  auto last     = original({{plan->Files()[1].FileMeta().file_path, 3}}, {{0, 0, 3}});
  auto pruned   = original({{other->Files()[0].FileMeta().file_path, 12000}}, {{0, 4086, 454}});
  auto baseline = pool->CurrentUsage();

  std::shared_mutex gate;
  for (bool allocating : {true, false}) {
    CAPTURE(allocating);
    pool->pause_alloc = allocating;
    pool->pause_free  = !allocating;
    std::stop_source stop;
    std::array<dv::read_timing, 1> slow{}, fast{};
    auto pending = std::async(std::launch::async, [&] {
      return read_sdk_deletions(plan.get(), 0, first, 1, stop.get_token(), slow, &gate);
    });
    REQUIRE(pool->entered.try_acquire_for(std::chrono::seconds(5)));
    // Same descriptor, same pool, independent stream. An operation-wide lock
    // would hit the bounded pause timeout before this call can return.
    auto same   = read_sdk_deletions(plan.get(), 0, first, 1, {}, fast, &gate);
    auto loaded = read_sdk_deletions(other.get(), 0, pruned, 1500);
    auto later  = read_sdk_deletions(plan.get(), 1, last, 0);
    if (allocating) stop.request_stop();
    pool->resume.release();
    if (allocating) {
      CHECK_THROWS_AS(pending.get(), sirius::query_interrupted);
    } else {
      auto resumed = pending.get();
      REQUIRE(resumed.size() == 1);
      CHECK(std::get<std::vector<uint8_t>>(resumed.front().mask) == std::vector<uint8_t>{15});
    }
    REQUIRE_FALSE(pool->timed_out);
    CHECK(slow[0].read_ns <= fast[0].begin_ns);
    check_completed_selection(fast[0]);
    CHECK(fast[0].end_ns <= slow[0].bitmap_ns);
    REQUIRE(same.size() == 1);
    CHECK(std::get<std::vector<uint8_t>>(same.front().mask) == std::vector<uint8_t>{15});
    REQUIRE(loaded.size() == 1);
    CHECK(std::get<std::vector<uint8_t>>(loaded.front().mask).at(0) == 2);
    CHECK(loaded.front().source == pruned.domain()->files.front());
    CHECK(measure_deletion_masks(pruned, 454, loaded).device == 58 + 16 + 454);
    REQUIRE(later.size() == 1);
    CHECK(later.front().source == last.domain()->files.front());
    CHECK(std::holds_alternative<no_deletions>(later.front().mask));
    CHECK(pool->CurrentUsage() == baseline);
  }
}

TEST_CASE("Paimon DV reservation bounds actual peak and returns partial allocations on refusal",
          "[.][dv3073sdk][dv3073sdk_host]")
{
  auto pool = std::make_shared<dv_test_pool>();
  auto plan = describe(fixture("history"), 4, pool);
  REQUIRE(plan->Files().size() == 2);
  auto const& file = plan->Files()[0];
  CHECK(dv::selection_share(4096, 1) == 4096);
  CHECK(dv::selection_share(4096, 4) == 1024);
  CHECK(dv::selection_share(0, 4) > 0);
  auto positions =
    original({{file.FileMeta().file_path, 4}, {plan->Files()[1].FileMeta().file_path, 3}},
             {{0, 0, 4}, {1, 0, 3}});
  std::array<dv::read_timing, 2> times{};
  auto const baseline = pool->CurrentUsage();
  pool->peak          = baseline;
  CHECK_THROWS_AS(read_sdk_deletions(plan.get(), 0, positions, 1, {}, std::span{times}.first(1)),
                  std::invalid_argument);
  CHECK(pool->peak == baseline);
  auto load = [&] { return read_sdk_deletions(plan.get(), 0, positions, 1, {}, times); };
  REQUIRE(load().size() == 2);
  check_completed_selection(times[0]);
  check_completed_selection(times[1]);
  REQUIRE(pool->peak > baseline);
  CHECK(pool->CurrentUsage() == baseline);
  auto const exact = pool->peak;
  std::shared_mutex gate;
  auto gated  = [&] { return read_sdk_deletions(plan.get(), 0, positions, 1, {}, {}, &gate); };
  pool->limit = exact - 1;
  CHECK_THROWS_AS(gated(), std::length_error);
  // One shared attempt and exactly one exclusive retry.
  REQUIRE(pool->refusals == 2);
  pool->refusals = 0;
  CHECK(pool->CurrentUsage() == baseline);

  pool->limit      = exact;
  pool->pause_free = true;
  std::array<std::future<std::vector<file_deletions>>, 4> readers;
  readers.front() = std::async(std::launch::async, gated);
  REQUIRE(pool->entered.try_acquire_for(std::chrono::seconds(5)));
  for (size_t i = 1; i < readers.size(); ++i)
    readers[i] = std::async(std::launch::async, gated);
  // A pending writer can block later shared readers. Wait for one refusal only.
  std::unique_lock lock(pool->mutex);
  bool contended =
    pool->refused.wait_for(lock, std::chrono::seconds(5), [&] { return pool->refusals != 0; });
  lock.unlock();
  pool->resume.release();
  REQUIRE(contended);
  for (auto& reader : readers) {
    auto masks = reader.get();
    REQUIRE(masks.size() == 2);
    CHECK(std::get<std::vector<uint8_t>>(masks.front().mask) == std::vector<uint8_t>{15});
    CHECK(std::holds_alternative<no_deletions>(masks.back().mask));
  }
  REQUIRE_FALSE(pool->timed_out);
  CHECK(pool->CurrentUsage() == baseline);

  // Model a stop arriving between the pre-lock check and exclusive acquisition.
  // A successful reread would not increase the pool's refusal count.
  struct retry_reader {
    std::exception_ptr failure;
    mutable int reads{};
    int ReadRowSelection() const
    {
      if (++reads == 1) std::rethrow_exception(failure);
      return 0;
    }
  };
  // A second attempt would succeed and hide a real allocator failure.
  retry_reader oom{std::make_exception_ptr(std::bad_alloc{})};
  CHECK_THROWS_AS(dv::read_selection(oom, &gate, [] {}), std::bad_alloc);
  CHECK(oom.reads == 1);

  retry_reader reader{std::make_exception_ptr(paimon_pool_exhausted{})};
  std::stop_source before_lock;
  auto check_stop = [&] {
    if (before_lock.stop_requested()) throw sirius::query_interrupted{};
    if (reader.reads == 1) before_lock.request_stop();
  };
  CHECK_THROWS_AS(dv::read_selection(reader, &gate, check_stop), sirius::query_interrupted);
  CHECK(reader.reads == 1);

  // Cancellation after a shared-lock pool refusal must abort before the exclusive reread.
  pool->refusals   = 0;
  pool->limit      = exact;
  pool->pause_free = true;
  std::stop_source cancel_retry;
  auto holder = std::async(std::launch::async, gated);
  REQUIRE(pool->entered.try_acquire_for(std::chrono::seconds(5)));
  auto waiter = std::async(std::launch::async, [&] {
    return read_sdk_deletions(plan.get(), 0, positions, 1, cancel_retry.get_token(), times, &gate);
  });
  {
    std::unique_lock retry_lock(pool->mutex);
    REQUIRE(pool->refused.wait_for(
      retry_lock, std::chrono::seconds(5), [&] { return pool->refusals == 1; }));
  }
  cancel_retry.request_stop();
  pool->resume.release();
  CHECK_THROWS_AS(waiter.get(), sirius::query_interrupted);
  REQUIRE(holder.get().size() == 2);
  CHECK(times[0].read_ns > 0);
  CHECK(times[0].bitmap_ns ==
        0);  // A successful reread timestamps the return before checking stop.
  CHECK(pool->refusals == 1);
  pool->refusals = 0;
  REQUIRE_FALSE(pool->timed_out);
  CHECK(pool->CurrentUsage() == baseline);

  pool->limit = exact - 1;
  CHECK_THROWS_AS(load(), std::length_error);
  CHECK(pool->CurrentUsage() == baseline);
  // One reader can finish on the exact peak while a second cannot take
  // its bytes. Refusal must not disturb the first reader or its retry.
  pool->limit      = exact;
  pool->pause_free = true;
  auto pending =
    std::async(std::launch::async, [&] { return read_sdk_deletions(plan.get(), 0, positions, 1); });
  REQUIRE(pool->entered.try_acquire_for(std::chrono::seconds(5)));
  CHECK(pool->CurrentUsage() == exact);
  CHECK_THROWS_AS(load(), std::length_error);
  pool->resume.release();
  auto completed = pending.get();
  REQUIRE_FALSE(pool->timed_out);
  REQUIRE(completed.size() == 2);
  CHECK(std::get<std::vector<uint8_t>>(completed.front().mask) == std::vector<uint8_t>{15});
  CHECK(pool->CurrentUsage() == baseline);
  REQUIRE(load().size() == 2);
  CHECK(pool->CurrentUsage() == baseline);

  pool->peak     = baseline;
  pool->refusals = 0;
  pool->limit    = std::numeric_limits<uint64_t>::max();
  auto* block    = static_cast<unsigned char*>(pool->Malloc(64, 64));
  REQUIRE(block != nullptr);
  block[0]               = 0x5a;
  auto const first_usage = pool->CurrentUsage();
  CHECK(first_usage == baseline + 64);
  pool->limit = first_usage + 127;
  CHECK_THROWS_AS(pool->Realloc(block, 64, 128, 64), paimon_pool_exhausted);
  CHECK(pool->refusals == 1);
  CHECK(pool->CurrentUsage() == first_usage);
  CHECK(block[0] == 0x5a);
  pool->limit = first_usage + 128;
  block       = static_cast<unsigned char*>(pool->Realloc(block, 64, 128, 64));
  REQUIRE(block != nullptr);
  CHECK(block[0] == 0x5a);
  CHECK(pool->CurrentUsage() == first_usage + 64);
  CHECK(pool->peak == first_usage + 128);
  CHECK(pool->peak <= pool->limit);
  pool->Free(block, 128);
  pool->pause_free = true;
  pool->Free(nullptr, 64);
  CHECK(pool->pause_free.load());
  pool->pause_free = false;
  CHECK(pool->CurrentUsage() == baseline);
}

TEST_CASE("Paimon DV distinguishes the planning pool limit from allocator failure",
          "[.][dv3073sdk][dv3073sdk_host]")
{
  auto pool = std::make_shared<dv_test_pool>();
  auto plan = describe(fixture("history"), 4, pool);
  REQUIRE(plan->GetReadType() == descriptor::ReadType::RAW_FILE);
  REQUIRE_FALSE(plan->Files().empty());
  auto positions = original({{plan->Files().front().FileMeta().file_path, 4}}, {{0, 0, 4}});
  auto load      = [&] { return read_sdk_deletions(plan.get(), 0, positions, 1); };
  auto baseline  = pool->CurrentUsage();
  pool->failure  = std::make_exception_ptr(paimon_pool_exhausted{});
  CHECK_THROWS_AS(load(), std::length_error);
  CHECK(pool->CurrentUsage() == baseline);
  std::shared_mutex gate;
  pool->failure = std::make_exception_ptr(std::bad_alloc{});
  CHECK_THROWS_AS(read_sdk_deletions(plan.get(), 0, positions, 1, {}, {}, &gate), std::bad_alloc);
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
  sirius::test::scoped_temp_directory temp;
  auto path = std::filesystem::path(temp.directory) / "private-table";
  std::filesystem::copy(fixture("history"), path, std::filesystem::copy_options::recursive);
  auto d = describe(path, 4);
  REQUIRE(d->GetReadType() == descriptor::ReadType::RAW_FILE);
  REQUIRE(d->Files().size() == 2);
  auto const& file = d->Files().front();
  auto positions   = original({{file.FileMeta().file_path, 4}}, {{0, 0, 4}});
  // The public descriptor deliberately hides the index path. Isolate the
  // snapshot's actual index by removing the candidate in a private copy.
  std::filesystem::path index;
  for (auto const& entry : std::filesystem::directory_iterator(path / "index")) {
    if (!entry.is_regular_file()) continue;
    auto away = path / "parked";
    std::filesystem::rename(entry.path(), away);
    bool referenced = !file.ReadRowSelection().ok();
    std::filesystem::rename(away, entry.path());
    if (referenced) {
      index = entry.path();
      break;
    }
  }
  REQUIRE_FALSE(index.empty());
  // History snapshot 4 stores a single vector. Feed the original frame in
  // SDK read order, then corrupt only its checksum, version and bounds.
  std::ifstream source(index, std::ios::binary);
  std::string bytes{std::istreambuf_iterator<char>{source}, {}};
  REQUIRE(bytes.size() == 28);
  auto valid = [](std::string const& data, int64_t offset = 1) {
    sirius::op::scan::detail::dv_index_stream input(
      std::make_unique<paimon::ByteArrayInputStream>(data.data(), data.size()));
    if (!input.Seek(offset, paimon::FS_SEEK_SET).ok()) return false;
    std::array<char, 15> buffer;
    for (int n : {4, 4, 15, 4}) {
      auto got = input.Read(buffer.data(), n);
      if (!got.ok() || got.value() != n) return false;
    }
    return true;
  };
  REQUIRE(valid(bytes));
  // Eight frames in one V1 container. Corrupt only the second checksum:
  // reading the first frame instead of seeking would silently pass that case.
  auto container    = bytes;
  auto const stride = bytes.size() - 1;
  for (int i = 1; i < 8; ++i)
    container.append(bytes, 1);
  container[2 * stride] ^= 1;
  std::array<std::future<bool>, 8> reads;
  for (size_t i = 0; i < reads.size(); ++i)
    reads[i] = std::async(std::launch::async, [&, i] { return valid(container, 1 + i * stride); });
  for (size_t i = 0; i < reads.size(); ++i)
    CHECK(reads[i].get() == (i != 1));
  auto bad_crc = bytes;
  bad_crc.back() ^= 1;
  REQUIRE_FALSE(valid(bad_crc));
  auto damaged = bytes;
  damaged[0] ^= 1;
  CHECK_FALSE(valid(damaged));
  CHECK_FALSE(valid(bytes.substr(0, bytes.size() - 1)));
  {
    auto short_bytes = bytes.substr(0, 5);
    sirius::op::scan::detail::dv_index_stream short_index(
      std::make_unique<paimon::ByteArrayInputStream>(short_bytes.data(), short_bytes.size()));
    auto seek_err = short_index.Seek(1, paimon::FS_SEEK_SET);
    REQUIRE(seek_err.IsInvalid());

    sirius::op::scan::detail::dv_index_stream partial(
      std::make_unique<paimon::ByteArrayInputStream>(bytes.data(), bytes.size()));
    REQUIRE(partial.Seek(1, paimon::FS_SEEK_SET).ok());
    std::array<char, 4> header{};
    auto head_read = partial.Read(header.data(), header.size());
    REQUIRE((head_read.ok() && head_read.value() == 4));
    auto close_err = partial.Close();
    REQUIRE(close_err.IsIOError());
  }
  {
    // A missing index under a directory containing "crc" must not leak the path.
    auto crc_path = std::filesystem::path(temp.directory) / "private-crc-table";
    std::filesystem::copy(fixture("history"), crc_path, std::filesystem::copy_options::recursive);
    auto crc_desc = describe(crc_path, 4);
    REQUIRE(crc_desc->Files().size() == 2);
    std::filesystem::remove_all(crc_path / "index");
    auto crc_pos = original({{crc_desc->Files().front().FileMeta().file_path, 4}}, {{0, 0, 4}});
    try {
      (void)read_sdk_deletions(crc_desc.get(), 0, crc_pos, 1);
      FAIL("missing DV index under crc directory became visible");
    } catch (std::runtime_error const& error) {
      auto const msg = std::string_view(error.what());
      CHECK(msg.starts_with("Paimon DV read failed: "));
      CHECK(msg.find("private-crc-table") == std::string_view::npos);
    }
  }
  auto parked = index;
  parked += ".parked";
  std::filesystem::rename(index, parked);
  // The index is absent. Bad slice coordinates must fail before even attempting SDK I/O.
  auto reject_slice = [&](std::vector<lineage_domain::file_run> runs) {
    auto bad = original({{file.FileMeta().file_path, 4}}, std::move(runs));
    std::array<dv::read_timing, 1> times{};
    CHECK_THROWS_AS(read_sdk_deletions(d.get(), 0, bad, 1, {}, times), std::invalid_argument);
    CHECK(times.front().begin_ns == 0);
  };
  reject_slice({{1, 0, 1}});
  reject_slice({{0, 3, 2}});
  reject_slice({{0, 2, 2}, {0, 1, 2}});
  // The invalid second file must be rejected before any read of the missing first index.
  auto wrong =
    original({{file.FileMeta().file_path, 4}, {d->Files()[1].FileMeta().file_path + ".other", 3}},
             {{0, 0, 4}, {1, 0, 3}});
  wrong.validate(7);
  std::array<dv::read_timing, 2> untouched{};
  CHECK_THROWS_AS(read_sdk_deletions(d.get(), 0, wrong, 1, {}, untouched), std::invalid_argument);
  CHECK(untouched[0].begin_ns == 0);
  CHECK(untouched[1].begin_ns == 0);
  try {
    (void)read_sdk_deletions(d.get(), 0, positions, 1);
    FAIL("missing DV index became visible");
  } catch (std::runtime_error const& error) {
    auto const msg = std::string_view(error.what());
    CHECK(msg.starts_with("Paimon DV read failed"));
    CHECK(msg.find("private-table") == std::string_view::npos);
  }
  // This pinned history index encodes a single Roaring32 run [0, 4).
  // Replace only the run container and its CRC32 in a private copy. A stale
  // checksum would exercise the CRC guard instead of the intended checks.
  auto reject = [&](std::string const& frame) {
    std::ofstream out(index, std::ios::binary);
    out.write(frame.data(), frame.size());
    out.close();
    REQUIRE(out.good());
    auto bad = file.ReadRowSelection();
    REQUIRE_FALSE(bad.ok());
    try {
      (void)read_sdk_deletions(d.get(), 0, positions, 1);
      FAIL("corrupt DV index became visible");
    } catch (std::runtime_error const& error) {
      auto const msg = std::string_view(error.what());
      CHECK(msg.starts_with("Paimon DV read failed: "));
      CHECK(msg.find("private-table") == std::string_view::npos);
    }
    std::filesystem::remove(index);
  };
  auto reject_run = [&](std::array<unsigned char, 12> tail) {
    auto frame = bytes;
    std::memcpy(frame.data() + 16, tail.data(), tail.size());
    REQUIRE(valid(frame));  // A framing or CRC failure would hide the invalid run.
    reject(frame);
  };
  // [1, 5) contains the first position outside this four-row file.
  reject_run({3, 0, 1, 0, 1, 0, 3, 0, 0x70, 0xdd, 0x69, 0xae});
  // [0, 3) is in bounds but disagrees with the declared cardinality of four.
  reject_run({2, 0, 1, 0, 0, 0, 2, 0, 0x1d, 0xd0, 0x3f, 0x14});
  // Keep the valid original run and change only its checksum.
  reject(bad_crc);
  reject(bytes.substr(0, bytes.size() - 1));
  std::filesystem::rename(parked, index);
  auto recovered = read_sdk_deletions(d.get(), 0, positions, 1);
  REQUIRE(recovered.size() == 1);
  CHECK(std::get<std::vector<uint8_t>>(recovered[0].mask) == std::vector<uint8_t>{15});
}

TEST_CASE("Paimon descriptor retains original bitmap coordinates across nonadjacent groups",
          "[.][dv3073sdk][dv3073sdk_host]")
{
  auto d = describe(fixture("groups"), 4);
  REQUIRE(d->GetReadType() == descriptor::ReadType::RAW_FILE);
  REQUIRE(d->Files().size() == 2);
  auto pos = original({{d->Files().front().FileMeta().file_path, 12000}},
                      {{0, 1816, 454}, {0, 4086, 454}, {0, 11804, 196}});
  CHECK_THROWS_AS(read_sdk_deletions(d.get(), 0, pos, 1499), std::length_error);
  auto masks = read_sdk_deletions(d.get(), 0, pos, 1500);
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
    std::vector<std::shared_ptr<descriptor const>> plans;
    std::vector<descriptor const*> splits;
    auto batch  = std::make_shared<decoded>();
    pending     = batch;
    auto domain = std::make_shared<lineage_domain>();
    for (auto name : names) {
      auto& plan = plans.emplace_back(describe(fixture(name), snapshot));
      REQUIRE(plan->GetReadType() == descriptor::ReadType::RAW_FILE);
      REQUIRE(plan->Files().size() == (snapshot == 4 ? 2u : 3u));
      splits.push_back(plan.get());
      for (auto const& file : plan->Files()) {
        auto const& path = file.FileMeta().file_path;
        auto& src        = batch->sources.emplace_back();
        src.datasource =
          sirius::io::open_datasource(ctx, path, cucascade::io::open_hint::parquet_footer_probe);
        REQUIRE(src.datasource);
        auto proof = resolve_parquet_metadata_with_identity(*src.datasource, 3073, path, options);
        REQUIRE(proof.identity == src.datasource->get_io_object().identity_cache_key());
        src.metadata = proof.artifact->file_metadata();

        REQUIRE(src.metadata->num_rows == file.FileMeta().row_count);
        auto const& groups = src.metadata->row_groups;
        REQUIRE(groups.size() == (file.FileMeta().row_count == 12000 ? 27u : 1u));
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
        REQUIRE(offset == file.FileMeta().row_count);
        // The native DV decoder reads every row group in physical order.
        if (!single) domain->file_runs.push_back({domain->files.size(), 0, offset});
        domain->files.push_back({path, offset});
        if (single) break;
      }
    }
    row_lineage positions{row_position_state::identity, std::move(domain)};
    auto masks = splits.size() == 1 ? read_sdk_deletions(splits.front(), 0, positions, exact.host)
                                    : read_sdk_deletions(splits, positions, exact.host);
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
