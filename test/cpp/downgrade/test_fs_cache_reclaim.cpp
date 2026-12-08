/*
 * Copyright 2026, Sirius Contributors.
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

#include "catch.hpp"
#include "downgrade/downgrade_executor.hpp"
#include "exec/multi_index_priority_queue.hpp"
#include "memory/topology_index.hpp"
#include "op/sirius_physical_operator.hpp"
#include "parallel/task.hpp"
#include "pipeline/task_scheduler.hpp"
#include "scan/test_utils.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius_context.hpp"
#include "utils/convertible_task_test_utils.hpp"
#include "utils/sirius_test_env.hpp"

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>

#include <absl/cleanup/cleanup.h>
#include <cucascade/cudf/datasource.hpp>
#include <cucascade/cudf/gpu_data_representation.hpp>
#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/rest/rest_reactor.hpp>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace cucascade::io::cache {

// The cache's existing friend seam lets these integration tests retain the handle and wait
// for subscriber disposal deterministically, without reaching into the evictor's queues.
struct fs_cache_test_access {
  static cache_handle prepared_reclaim_handle(fs_cache& cache,
                                              io_object const& object,
                                              std::span<const byte_range> ranges)
  {
    auto handle = cache.initiate_prefetching_request(object, ranges);
    REQUIRE(cache.prepare(handle, false) == prepare_result::prepared);
    return handle;
  }
};

}  // namespace cucascade::io::cache

namespace sirius::pipeline {

struct host_collection_test_access {
  static void before_retry(task_scheduler& scheduler,
                           std::function<void(gpu_pipeline_task_local_state&)> hook)
  {
    scheduler._gpu_executors.at(0)->_before_collection_retry_for_testing = std::move(hook);
  }
};

}  // namespace sirius::pipeline

namespace {

using namespace std::chrono_literals;
using cucascade::memory::Tier;
using sirius::parallel::downgrade_executor;
namespace cache = cucascade::io::cache;

struct temporary_file {
  std::filesystem::path path = std::filesystem::temp_directory_path() /
                               ("sirius_fs_cache_reclaim_" + std::to_string(::getpid()) + "_" +
                                std::to_string(reinterpret_cast<std::uintptr_t>(this)));

  explicit temporary_file(std::size_t bytes)
  {
    std::ofstream output(path, std::ios::binary);
    std::vector<char> data(bytes, 'x');
    output.write(data.data(), static_cast<std::streamsize>(data.size()));
    REQUIRE(output.good());
  }

  explicit temporary_file(std::string const& contents)
  {
    std::ofstream output(path);
    output << contents;
    REQUIRE(output.good());
  }

  ~temporary_file()
  {
    std::error_code error;
    std::filesystem::remove(path, error);
  }
};

std::shared_ptr<const sirius::memory::topology_index> single_gpu_topology()
{
  cucascade::memory::system_topology_info topology;
  topology.num_gpus = 1;
  cucascade::memory::gpu_topology_info gpu;
  gpu.id        = 0;
  gpu.numa_node = 0;
  topology.gpus.push_back(std::move(gpu));
  return std::make_shared<sirius::memory::topology_index>(topology, std::vector<int>{0});
}

std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> reclaim_memory_manager()
{
  sirius::converter_registry::reset_for_testing();
  cucascade::memory::reservation_manager_configurator builder;
  // Unlike the general scan fixture's 75% reservation limit / 85% trigger,
  // these thresholds can be crossed with reservations alone (no large allocation).
  builder.set_number_of_gpus(1)
    .set_gpu_usage_limit(2ull << 30)
    .set_reservation_fraction_per_gpu(0.75)
    .set_per_numa_region_capacity(512ull << 20)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(1.0)
    .set_downgrade_fractions_per_numa_region(0.8, 0.7);
  auto memory =
    std::make_unique<sirius::memory::sirius_memory_reservation_manager>(builder.build());
  sirius::converter_registry::initialize();
  return memory;
}

sirius::scan_manager::scan_manager_config cached_scan_config(double floor_fraction)
{
  sirius::scan_manager::scan_manager_config config;
  config.thread_pool.num_threads               = 1;
  config.uring_n_reactors                      = 1;
  config.cache.mode                            = cache::cache_mode::cucs;
  config.cache.eviction                        = cache::eviction_policy::lru;
  config.cache.min_prefetching_budget_fraction = floor_fraction;
  config.apply_cache_mode();
  return config;
}

struct reclaim_fixture {
  temporary_file file{16ull << 20};
  std::unique_ptr<sirius::memory::sirius_memory_reservation_manager> memory =
    reclaim_memory_manager();
  sirius::exec::query_lifecycle_registry lifecycle;
  sirius::data::data_repository_manager_registry repositories;
  sirius::scan_manager::sirius_scan_manager scans;
  std::unique_ptr<downgrade_executor> executor;

  explicit reclaim_fixture(std::optional<std::size_t> floor_chunks = 0)
    : scans(lifecycle,
            cached_scan_config([&] {
              if (!floor_chunks) { return cache::config{}.min_prefetching_budget_fraction; }
              if (*floor_chunks == 0) { return 0.0; }
              auto* host       = sirius::scan_test_utils::get_space(*memory, Tier::HOST);
              auto const chunk = host->get_memory_resource_of<Tier::HOST>()->get_block_size();
              return static_cast<double>(*floor_chunks * chunk - chunk / 2) /
                     static_cast<double>(host->get_max_memory());
            }()),
            *memory,
            single_gpu_topology())
  {
  }

  cache::fs_cache& fs_cache()
  {
    auto* result = scans.io_ctx()->cache();
    REQUIRE(result != nullptr);
    REQUIRE(result->is_armed());
    return *result;
  }

  cache::cache_handle prepare(std::size_t first_chunk, std::size_t count)
  {
    auto& cache = fs_cache();
    auto object = scans.io_ctx()->open_io_object(file.path.string());
    std::vector<cucascade::io::byte_range> ranges{
      {static_cast<std::int64_t>(first_chunk * cache.chunk_size()),
       static_cast<std::int64_t>(count * cache.chunk_size())}};
    auto handle = cache::fs_cache_test_access::prepared_reclaim_handle(cache, *object, ranges);
    REQUIRE(handle.chunks() != nullptr);
    REQUIRE(handle.chunks()->size() == count);
    return handle;
  }

  void start(
    Tier tier                                                                     = Tier::HOST,
    bool bind_cache                                                               = true,
    std::chrono::milliseconds monitor_period                                      = 0ms,
    sirius::exec::multi_index_priority_queue<sirius::parallel::itask>* task_queue = nullptr)
  {
    auto* space = sirius::scan_test_utils::get_space(*memory, tier);
    REQUIRE(space != nullptr);
    sirius::exec::downgrade_executor_config config{
      .thread_pool    = {.num_threads = 1, .thread_name_prefix = "cache_reclaim"},
      .monitor_period = monitor_period};
    executor = std::make_unique<downgrade_executor>(
      lifecycle, config, repositories, space->get_id(), space, *memory, task_queue);
    if (bind_cache) { executor->set_fs_cache(&fs_cache()); }
    executor->start();
  }
};

void dispose_and_wait(reclaim_fixture& fixture, cache::cache_handle& handle)
{
  handle.update(cache::scan_stage::disposed);
  // Disposal alone does not wake the evictor to release subscribers. An empty-range
  // fadvise request wakes it without allocating or evicting chunks needed by the test.
  auto wake = fixture.scans.create_datasource(fixture.file.path.string());
  wake->fadvise({}, 0);
  auto const chunks = handle.chunks();
  REQUIRE(chunks != nullptr);
  auto const unsubscribed = [&] {
    return std::ranges::all_of(*chunks,
                               [](auto* chunk) { return chunk->state.get_subscribers() == 0; });
  };
  auto const deadline = std::chrono::steady_clock::now() + 5s;
  while (!unsubscribed() && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  REQUIRE(unsubscribed());
}

template <typename Predicate>
bool wait_until(Predicate predicate, std::chrono::milliseconds timeout = 5s)
{
  auto const deadline = std::chrono::steady_clock::now() + timeout;
  while (!predicate()) {
    if (std::chrono::steady_clock::now() >= deadline) { return false; }
    std::this_thread::sleep_for(1ms);
  }
  return true;
}

template <typename T>
auto cancel_query_on_exit(duckdb::Connection& connection, std::future<T>& future)
{
  return absl::Cleanup{[&] {
    if (!future.valid() || future.wait_for(0s) == std::future_status::ready) { return; }
    connection.Interrupt();
    if (future.wait_for(5s) != std::future_status::ready) {
      // Unwinding would block on the async future. The query still owns fixture references.
      std::fputs("HOST collection test query did not stop after interruption\n", stderr);
      std::abort();
    }
  }};
}

struct collection_retry_gate {
  std::promise<void> entered;
  std::promise<void> release;
  std::shared_future<void> released = release.get_future().share();
  std::atomic<bool> first{true};

  void wait()
  {
    if (first.exchange(false)) {
      entered.set_value();
      released.wait();
    }
  }
};

/// Holds chunks in `loading`, as an in-flight read would: no reclaim mode may take them.
class loading_hold {
 public:
  explicit loading_hold(cache::cache_handle const& handle)
  {
    for (auto* chunk : *handle.chunks()) {
      cache::chunk_fill fill{};
      if (!chunk->state.take_loading(fill)) {
        // The destructor does not run for a throwing constructor: revert what was taken.
        release();
        FAIL("a prepared chunk could not be moved to loading");
      }
      _chunks.push_back(chunk);
    }
  }
  ~loading_hold() { release(); }
  loading_hold(loading_hold const&)            = delete;
  loading_hold& operator=(loading_hold const&) = delete;

  void release()
  {
    for (auto* chunk : _chunks) {
      [[maybe_unused]] bool const reverted = chunk->state.mark_load_failed();
    }
    _chunks.clear();
  }

 private:
  std::vector<cache::cached_chunk*> _chunks;
};

// Merely sizing this candidate proves the repository path was entered. No converter is
// needed: an idle cache hit must satisfy the request before any repository work is planned.
class counted_host_representation : public cucascade::idata_representation {
 public:
  counted_host_representation(cucascade::memory::memory_space& space,
                              std::atomic<std::size_t>& size_reads)
    : idata_representation(space), size_reads_(size_reads)
  {
  }

  std::size_t get_size_in_bytes() const override
  {
    size_reads_.fetch_add(1);
    return 4096;
  }
  std::size_t get_uncompressed_data_size_in_bytes() const override { return get_size_in_bytes(); }
  std::unique_ptr<cucascade::idata_representation> clone(::cuda::stream_ref) const override
  {
    throw std::logic_error("the repository candidate must not be spilled");
  }

 private:
  std::atomic<std::size_t>& size_reads_;
};

}  // namespace

TEST_CASE("HOST reclaim keeps chunks inside the prefetch reservation",
          "[downgrade_executor][fs_cache]")
{
  reclaim_fixture fixture{8};
  auto idle = fixture.prepare(0, 2);
  auto live = fixture.prepare(2, 2);
  dispose_and_wait(fixture, idle);
  auto& cache = fixture.fs_cache();
  auto* host  = sirius::scan_test_utils::get_space(*fixture.memory, Tier::HOST);
  REQUIRE(host != nullptr);
  auto const available = host->get_available_memory();
  auto const claimed   = cache.claimed_bytes();
  REQUIRE(claimed == 4 * cache.chunk_size());
  REQUIRE(cache.releasable_bytes() == 0);
  fixture.start();

  CHECK(fixture.executor->request_free_memory_and_wait(claimed) == 0);
  CHECK(cache.claimed_bytes() == claimed);
  CHECK(host->get_available_memory() == available);
  CHECK(cache.releasable_bytes() == 0);
  for (auto const* handle : {&idle, &live}) {
    for (auto* chunk : *handle->chunks()) {
      CHECK(chunk->state.get_state() == cache::chunk_state::allocated);
    }
  }
}

TEST_CASE("HOST reclaim credits only bytes above the prefetch reservation",
          "[downgrade_executor][fs_cache]")
{
  reclaim_fixture fixture{2};
  auto idle = fixture.prepare(0, 4);
  dispose_and_wait(fixture, idle);
  auto& cache = fixture.fs_cache();
  auto* host  = sirius::scan_test_utils::get_space(*fixture.memory, Tier::HOST);
  REQUIRE(host != nullptr);
  auto const available = host->get_available_memory();
  auto const chunk     = cache.chunk_size();
  REQUIRE(cache.claimed_bytes() == 4 * chunk);
  REQUIRE(cache.releasable_bytes() == 2 * chunk);
  fixture.start();

  CHECK(fixture.executor->request_free_memory_and_wait(4 * chunk) == 2 * chunk);
  CHECK(cache.claimed_bytes() == 2 * chunk);
  CHECK(host->get_available_memory() - available == 2 * chunk);
  CHECK(fixture.executor->request_free_memory_and_wait(chunk) == 0);
  CHECK(cache.claimed_bytes() == 2 * chunk);
}

TEST_CASE("HOST monitor does not re-fire on a cache it cannot shrink",
          "[downgrade_executor][fs_cache]")
{
  reclaim_fixture fixture{8};
  auto live          = fixture.prepare(0, 4);
  auto& cache        = fixture.fs_cache();
  auto const claimed = cache.claimed_bytes();
  auto* host         = sirius::scan_test_utils::get_space(*fixture.memory, Tier::HOST);
  REQUIRE(host != nullptr);
  auto pressure = host->make_reservation_upto(host->get_max_memory());
  REQUIRE(host->should_downgrade_memory());
  fixture.start(Tier::HOST, true, 1ms);

  std::this_thread::sleep_for(100ms);
  CHECK(fixture.executor->monitor_requests_issued_for_testing() == 0);
  CHECK(cache.claimed_bytes() == claimed);
  pressure.reset();
}

TEST_CASE("HOST monitor reclaims the cache once and then backs off",
          "[downgrade_executor][fs_cache]")
{
  reclaim_fixture fixture{0};
  auto live   = fixture.prepare(0, 4);
  auto& cache = fixture.fs_cache();
  auto* host  = sirius::scan_test_utils::get_space(*fixture.memory, Tier::HOST);
  REQUIRE(host != nullptr);
  auto pressure = host->make_reservation_upto(host->get_max_memory());
  REQUIRE(host->should_downgrade_memory());
  fixture.start(Tier::HOST, true, 1ms);

  auto const deadline = std::chrono::steady_clock::now() + 5s;
  while (cache.claimed_bytes() != 0 && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  REQUIRE(cache.claimed_bytes() == 0);
  auto const requests = fixture.executor->monitor_requests_issued_for_testing();
  REQUIRE(requests >= 1);
  std::this_thread::sleep_for(50ms);
  CHECK(fixture.executor->monitor_requests_issued_for_testing() == requests);
  pressure.reset();
}

TEST_CASE("HOST downgrade satisfies a target from idle cache before repositories",
          "[downgrade_executor][fs_cache]")
{
  std::atomic<std::size_t> size_reads{0};
  reclaim_fixture fixture;
  auto idle = fixture.prepare(0, 2);
  auto live = fixture.prepare(2, 2);
  dispose_and_wait(fixture, idle);

  auto const query_id = sirius::make_query_id(1);
  fixture.lifecycle.open_query(query_id);
  auto& manager = *fixture.repositories.create_for_query(query_id);
  auto* host    = sirius::scan_test_utils::get_space(*fixture.memory, Tier::HOST);
  REQUIRE(host != nullptr);
  auto batch = cucascade::data_batch::make(
    1, std::make_unique<counted_host_representation>(*host, size_reads));
  auto repository = std::make_unique<cucascade::shared_data_repository>();
  repository->add_data_batch(batch);
  manager.add_new_repository(1, "out", std::move(repository));

  auto& cache        = fixture.fs_cache();
  auto const claimed = cache.claimed_bytes();
  auto const reads   = size_reads.load();
  fixture.start();
  auto const freed = fixture.executor->request_free_memory_and_wait(1);

  CHECK(freed == cache.chunk_size());
  CHECK(cache.claimed_bytes() == claimed - freed);
  CHECK(size_reads.load() == reads);
  CHECK(batch->to_read_only().get_memory_space()->get_tier() == Tier::HOST);
  // Meeting the target in the idle pass must not also force-evict subscribed chunks.
  for (auto* chunk : *live.chunks()) {
    CHECK(chunk->state.get_state() == cache::chunk_state::allocated);
  }
}

TEST_CASE("HOST downgrade without DISK skips repository and task spills",
          "[downgrade_executor][fs_cache]")
{
  std::atomic<std::size_t> repository_reads{0};
  std::atomic<std::size_t> task_reads{0};
  sirius::exec::multi_index_priority_queue<sirius::parallel::itask> tasks{
    sirius::test::flat_key_extractor()};
  reclaim_fixture fixture;
  auto* host = sirius::scan_test_utils::get_space(*fixture.memory, Tier::HOST);
  REQUIRE(host != nullptr);
  REQUIRE(fixture.memory->get_memory_spaces_for_tier(Tier::DISK).empty());

  auto const query_id = sirius::make_query_id(1);
  fixture.lifecycle.open_query(query_id);
  auto& manager         = *fixture.repositories.create_for_query(query_id);
  auto repository_batch = cucascade::data_batch::make(
    1, std::make_unique<counted_host_representation>(*host, repository_reads));
  auto repository = std::make_unique<cucascade::shared_data_repository>();
  repository->add_data_batch(repository_batch);
  manager.add_new_repository(1, "out", std::move(repository));

  for (std::uint64_t id : {2, 3}) {
    auto batch = cucascade::data_batch::make(
      id, std::make_unique<counted_host_representation>(*host, task_reads));
    REQUIRE(tasks.push(sirius::test::make_test_gpu_task(id, {batch})));
  }

  auto const reads_before = std::pair{repository_reads.load(), task_reads.load()};
  fixture.start(Tier::HOST, /*bind_cache=*/false, 0ms, &tasks);
  CHECK(fixture.executor->request_free_memory_and_wait(1) == 0);
  // Sizing a candidate would prove TIER 1 or TIER 2 ran with nothing to convert into; an
  // extracted task would also have been requeued behind its sibling.
  CHECK(repository_reads.load() == reads_before.first);
  CHECK(task_reads.load() == reads_before.second);
  CHECK(tasks.size() == 2);
  for (std::uint64_t id : {2, 3}) {
    auto task = tasks.try_pop();
    REQUIRE(task.has_value());
    CHECK((*task)->get_task_id() == id);
  }
  fixture.executor->stop();
}

TEST_CASE("HOST monitor without DISK backs off while the cache cannot release anything",
          "[downgrade_executor][fs_cache]")
{
  reclaim_fixture fixture{0};
  auto live   = fixture.prepare(0, 4);
  auto& cache = fixture.fs_cache();
  REQUIRE(cache.releasable_bytes() == cache.claimed_bytes());
  auto* host = sirius::scan_test_utils::get_space(*fixture.memory, Tier::HOST);
  REQUIRE(host != nullptr);
  auto pressure = host->make_reservation_upto(host->get_max_memory());
  REQUIRE(host->should_downgrade_memory());

  loading_hold hold{live};
  auto const claimed = cache.claimed_bytes();
  fixture.start(Tier::HOST, true, 1ms);
  // Without back-off the 1 ms monitor re-fires about 200 times in this window. With it, the
  // intervals double from 1 ms, so about 8 requests fit.
  std::this_thread::sleep_for(200ms);
  auto const stalled_requests = fixture.executor->monitor_requests_issued_for_testing();
  CHECK(stalled_requests >= 1);
  CHECK(stalled_requests <= 20);
  CHECK(cache.claimed_bytes() == claimed);

  // Back-off is a timer, not a latch: once the reads finish the monitor reclaims within the cap.
  hold.release();
  CHECK(wait_until([&] { return cache.claimed_bytes() == 0; }));
  pressure.reset();
}

TEST_CASE("HOST downgrade force-reclaims only an unmet byte target",
          "[downgrade_executor][fs_cache]")
{
  reclaim_fixture fixture;
  auto live          = fixture.prepare(0, 2);
  auto& cache        = fixture.fs_cache();
  auto const claimed = cache.claimed_bytes();
  fixture.start();

  CHECK(fixture.executor->request_free_memory_and_wait(0) == 0);
  CHECK(fixture.executor->request_downgrade([] { return false; }).get() == 0);
  CHECK(cache.claimed_bytes() == claimed);

  auto const freed = fixture.executor->request_free_memory_and_wait(1);
  CHECK(freed == cache.chunk_size());
  CHECK(cache.claimed_bytes() == claimed - freed);
  // An unattainable target returns only the chunks actually handed back, not its demand.
  CHECK(fixture.executor->request_free_memory_and_wait(claimed * 2) == claimed - freed);
  CHECK(cache.claimed_bytes() == 0);
}

TEST_CASE("GPU downgrade ignores the HOST cache binding", "[downgrade_executor][fs_cache]")
{
  reclaim_fixture fixture;
  auto live          = fixture.prepare(0, 2);
  auto const claimed = fixture.fs_cache().claimed_bytes();
  fixture.start(Tier::GPU);

  CHECK(fixture.executor->request_free_memory_and_wait(claimed) == 0);
  CHECK(fixture.fs_cache().claimed_bytes() == claimed);
}

TEST_CASE("HOST downgrade tolerates no cache and paused rebinding",
          "[downgrade_executor][fs_cache][downgrade_lifecycle]")
{
  reclaim_fixture fixture;
  fixture.start(Tier::HOST, false);
  CHECK(fixture.executor->request_free_memory_and_wait(1) == 0);
  CHECK_THROWS_AS(fixture.executor->set_fs_cache(&fixture.fs_cache()), std::logic_error);

  fixture.executor->pause();
  fixture.executor->pause();
  fixture.executor->set_fs_cache(&fixture.fs_cache());
  fixture.executor->resume();
  fixture.executor->resume();
  auto live = fixture.prepare(0, 1);
  CHECK(fixture.executor->request_free_memory_and_wait(1) == fixture.fs_cache().chunk_size());

  fixture.executor->pause();
  fixture.executor->set_fs_cache(nullptr);
  fixture.executor->stop();
  REQUIRE_NOTHROW(fixture.executor->resume());
  fixture.executor->start();
  CHECK(fixture.executor->request_free_memory_and_wait(1) == 0);
}

TEST_CASE("HOST monitor stays quiet while paused and restarts on resume",
          "[downgrade_executor][fs_cache][downgrade_lifecycle]")
{
  reclaim_fixture fixture{0};
  auto live          = fixture.prepare(0, 4);
  auto& cache        = fixture.fs_cache();
  auto const claimed = cache.claimed_bytes();
  auto* host         = sirius::scan_test_utils::get_space(*fixture.memory, Tier::HOST);
  REQUIRE(host != nullptr);
  REQUIRE_FALSE(host->should_downgrade_memory());
  fixture.start(Tier::HOST, true, 1ms);
  fixture.executor->pause();

  auto pressure = host->make_reservation_upto(host->get_max_memory());
  REQUIRE(host->should_downgrade_memory());
  std::this_thread::sleep_for(50ms);
  CHECK(fixture.executor->monitor_requests_issued_for_testing() == 0);
  CHECK(cache.claimed_bytes() == claimed);

  // Only a restarted monitor can notice the pressure: no request is queued to carry it.
  fixture.executor->resume();
  CHECK(wait_until([&] { return cache.claimed_bytes() == 0; }));
  CHECK(fixture.executor->monitor_requests_issued_for_testing() >= 1);
  pressure.reset();
}

TEST_CASE("A delayed HOST reclaim does not hold up ready requests and is canceled on pause",
          "[downgrade_executor][fs_cache][downgrade_lifecycle]")
{
  reclaim_fixture fixture;
  fixture.start();
  std::promise<std::exception_ptr> done;
  auto delayed = done.get_future();
  fixture.executor->request_free_memory(
    1,
    [] { return false; },
    [done = std::move(done)](std::size_t, std::exception_ptr error) mutable noexcept {
      done.set_value(error);
    },
    1min);

  auto ready = fixture.executor->request_free_memory(1);
  REQUIRE(ready.wait_for(2s) == std::future_status::ready);
  CHECK(ready.get() == 0);
  CHECK(delayed.wait_for(0ms) == std::future_status::timeout);
  fixture.executor->pause();
  REQUIRE(delayed.wait_for(0ms) == std::future_status::ready);
  CHECK(delayed.get() != nullptr);
}

TEST_CASE("The HOST retry timer enqueues due requests and restarts after pause",
          "[downgrade_executor][fs_cache][downgrade_lifecycle]")
{
  reclaim_fixture fixture;
  fixture.start();
  auto submit = [&](std::chrono::milliseconds delay) {
    std::promise<std::exception_ptr> done;
    auto result = done.get_future();
    fixture.executor->request_free_memory(
      0,
      [] { return true; },
      [done = std::move(done)](std::size_t, std::exception_ptr error) mutable noexcept {
        done.set_value(error);
      },
      delay);
    return result;
  };

  auto later = submit(1min);
  auto retry = submit(10ms);
  REQUIRE(retry.wait_for(2s) == std::future_status::ready);
  CHECK(retry.get() == nullptr);
  CHECK(later.wait_for(0ms) == std::future_status::timeout);

  fixture.executor->pause();
  REQUIRE(later.wait_for(0ms) == std::future_status::ready);
  CHECK(later.get() != nullptr);
  fixture.executor->resume();
  auto after_resume = submit(10ms);
  REQUIRE(after_resume.wait_for(2s) == std::future_status::ready);
  CHECK(after_resume.get() == nullptr);
}

TEST_CASE("HOST requests accepted by concurrent producers settle on pause",
          "[downgrade_executor][fs_cache][downgrade_lifecycle]")
{
  reclaim_fixture fixture;
  fixture.start();
  constexpr std::size_t producer_count = 4;
  std::atomic<std::size_t> entered{0};
  auto completions = std::make_shared<std::atomic<std::size_t>>(0);
  std::promise<void> release;
  auto released = release.get_future().share();
  std::vector<std::future<std::size_t>> producers;
  absl::Cleanup unblock = [&] { release.set_value(); };
  for (std::size_t i = 0; i < producer_count; ++i) {
    producers.push_back(std::async(std::launch::async, [&, completions, released] {
      auto submit = [&](std::chrono::milliseconds delay) {
        fixture.executor->request_free_memory(
          0,
          [] { return true; },
          [completions](std::size_t, std::exception_ptr) noexcept {
            completions->fetch_add(1, std::memory_order_relaxed);
          },
          delay);
      };
      submit(1min);
      entered.fetch_add(1, std::memory_order_release);
      std::size_t accepted = 1;
      if (released.wait_for(5s) != std::future_status::ready) { return accepted; }
      for (std::size_t attempt = 0; attempt < 32; ++attempt) {
        try {
          submit(attempt % 2 == 0 ? 0ms : 1min);
          ++accepted;
        } catch (const std::runtime_error&) {
          break;
        }
      }
      return accepted;
    }));
  }

  REQUIRE(wait_until([&] { return entered.load(std::memory_order_acquire) == producer_count; }));
  std::move(unblock).Invoke();
  fixture.executor->pause();
  std::size_t accepted = 0;
  for (auto& producer : producers) {
    REQUIRE(producer.wait_for(2s) == std::future_status::ready);
    accepted += producer.get();
  }
  CHECK(accepted >= producer_count);
  CHECK(completions->load(std::memory_order_relaxed) == accepted);
}

namespace {

/// One SiriusContext whose HOST executor binds the default local cache, with no DISK tier and a
/// monitor too slow to interfere. Holds a maintenance slot, as `reset_sirius_cache()` does.
struct sirius_reset_env {
  temporary_file config{std::string{R"yaml(sirius:
  topology:
    num_gpus: 1
  memory:
    gpu:
      usage_limit_fraction: 0.05
      reservation_limit_fraction: 0.04
      downgrade_trigger_fraction: 0.04
      downgrade_stop_fraction: 0.02
    host:
      capacity_bytes: 536870912
      reservation_limit_fraction: 0.9
      downgrade_trigger_fraction: 0.8
      downgrade_stop_fraction: 0.7
  executor:
    pipeline:
      num_threads: 1
    downgrade:
      num_threads: 1
      monitor_period: 60000ms
    scan_manager:
      num_threads: 1
      uring_n_reactors: 1
      cache:
        mode: cucs
        eviction: lru
        min_prefetching_budget_fraction: 0.0
  telemetry:
    enable_quent: false
)yaml"}};
  temporary_file file{16ull << 20};
  std::unique_ptr<duckdb::DuckDB> database = sirius::test::open_sirius_db(nullptr, config.path);
  duckdb::Connection connection{*database};
  duckdb::shared_ptr<duckdb::SiriusContext> context =
    connection.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  std::optional<duckdb::SiriusContext::SlotGuard> maintenance;

  sirius_reset_env()
  {
    REQUIRE(context != nullptr);
    maintenance.emplace(
      *context, *connection.context, sirius::exec::query_admission::access::maintenance);
  }

  sirius::scan_manager::sirius_scan_manager& scans() { return context->get_scan_manager(); }

  downgrade_executor& host_executor()
  {
    auto hosts = context->get_memory_manager().get_memory_spaces_for_tier(Tier::HOST);
    REQUIRE_FALSE(hosts.empty());
    return context->get_downgrade_executor(hosts.front()->get_id());
  }

  /// Fill two chunks of the current local cache and return the datasource whose handle
  /// subscribes to them.
  std::shared_ptr<cucascade::io::datasource> populate()
  {
    auto datasource = scans().create_datasource(file.path.string());
    REQUIRE(datasource != nullptr);
    auto* cache = scans().io_ctx()->cache();
    REQUIRE(cache != nullptr);
    std::vector<cudf::io::text::byte_range_info> ranges{
      {0, static_cast<std::int64_t>(2 * cache->chunk_size())}};
    datasource->fadvise(ranges, 0);
    REQUIRE(datasource->prepare_prefetch(false) == cucascade::io::prepare_result::prepared);
    REQUIRE(cache->claimed_bytes() > 0);
    return datasource;
  }

  /// The executor is bound to the current cache: it reclaims what a fresh population claimed.
  void check_bound_to_current_cache()
  {
    auto* cache = scans().io_ctx()->cache();
    REQUIRE(cache != nullptr);
    CHECK(cache->claimed_bytes() == 0);
    auto live          = populate();
    auto const claimed = cache->claimed_bytes();
    CHECK(host_executor().request_free_memory_and_wait(claimed) == claimed);
    CHECK(cache->claimed_bytes() == 0);
  }
};

}  // namespace

TEST_CASE("SiriusContext reset rebinds HOST reclaim to each rebuilt local cache",
          "[downgrade_executor][fs_cache][reset_cache][isolated_context]")
{
  sirius_reset_env env;
  // Prime the initial cache too: the first reset must safely discard resident buffers.
  env.populate().reset();
  for (int round = 0; round < 2; ++round) {
    CAPTURE(round);
    env.context->reset_caches();
    env.check_bound_to_current_cache();
  }
}

TEST_CASE("HOST result reclaim stalls accumulate only while awaiting reclaim",
          "[downgrade_executor][fs_cache][host_reclaim_timing]")
{
  using retry_state  = sirius::pipeline::gpu_pipeline_task_local_state::result_collection_retry;
  const auto started = retry_state::clock::time_point{} + 1h;
  retry_state retry{};

  CHECK(retry.reclaim_deadline == retry_state::clock::time_point::max());
  retry.begin_reclaim(started);
  retry.complete_reclaim(1s, false);
  CHECK_FALSE(retry.reclaim_stalled());

  // Time queued for GPU admission does not count toward the stall budget.
  retry.begin_reclaim(started + 9s);
  retry.complete_reclaim(3s, false);
  CHECK_FALSE(retry.reclaim_stalled());
  retry.begin_reclaim(started + 13s);
  retry.complete_reclaim(1s, false);
  CHECK(retry.reclaim_stalled());

  retry.begin_reclaim(started + 14s);
  retry.complete_reclaim(500ms, true);
  CHECK_FALSE(retry.reclaim_stalled());
  CHECK(retry.reclaim_deadline == started + 15s);
}

TEST_CASE("Materialized results acquire HOST staging through task admission",
          "[operator][physical_result_collector][result_cache_pressure_repro][isolated_context]")
{
  bool const two_host_pools    = GENERATE(false, true);
  bool const single_submission = GENERATE(false, true);
  CAPTURE(two_host_pools, single_submission);
  const bool excess_cache = !two_host_pools && !single_submission;
  // Each variant owns its context. Allow it to initialize the registry with its own chunk size.
  sirius::converter_registry::reset_for_testing();
  absl::Cleanup reset_converters = [] { sirius::converter_registry::reset_for_testing(); };
  // The portable pool has its own allocator and downgrade executor, even on single-NUMA CI.
  std::string config_text = "sirius:\n";
  if (!two_host_pools) { config_text += "  max_concurrent_queries: 2\n"; }
  config_text += R"yaml(
  operator_params:
    max_sort_partition_bytes: 16KiB
  topology:
    num_gpus: 1
  space:
    gpu:
      - device_id: 0
        memory_capacity: 2GiB
        reservation_limit_fraction: 0.5
    host:
      - numa_id: 0
        memory_capacity: 512MiB
        reservation_limit_fraction: )yaml";
  config_text += excess_cache ? "0.875\n" : "1.0\n";
  config_text += R"yaml(        initial_number_pools: 1
        pool_size: 1
        block_size: 1MiB
)yaml";
  if (two_host_pools) {
    config_text += R"yaml(      - numa_id: -1
        memory_capacity: 512MiB
        reservation_limit_fraction: 1.0
        initial_number_pools: 1
        pool_size: 1
        block_size: 1MiB
)yaml";
  }
  config_text += R"yaml(
  executor:
    pipeline:
      num_threads: 1
    downgrade:
      num_threads: 1
      monitor_period: 0ms
)yaml";
  if (single_submission) { config_text += "      copy_chunk_bytes: 0\n"; }
  config_text += R"yaml(    scan_manager:
      num_threads: 1
      uring_n_reactors: 1
      cache:
        mode: cucs
        eviction: lru
        min_prefetching_budget_fraction: 0.0
        eviction_threshold_fraction: 1.0
)yaml";
  temporary_file config{config_text};
  auto database = sirius::test::open_sirius_db(nullptr, config.path);
  duckdb::Connection connection(*database);
  auto context = connection.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(context != nullptr);
  CHECK(context->get_config().get_downgrade_executor_config().copy_chunk_bytes ==
        (single_submission ? 0 : 1ull << 30));
  auto hosts = context->get_memory_manager().get_memory_spaces_for_tier(Tier::HOST);
  REQUIRE(hosts.size() == (two_host_pools ? 2 : 1));
  auto* host     = const_cast<cucascade::memory::memory_space*>(hosts.back());
  auto* resource = host->get_memory_resource_of<Tier::HOST>();
  auto block     = resource->get_block_size();
  std::unique_ptr<cucascade::memory::reservation> first_pool_pressure;
  if (two_host_pools) {
    auto* first = const_cast<cucascade::memory::memory_space*>(hosts.front());
    // Keep the first pool full of memory the reclaimer cannot free. Leave the cache to fill
    // the second pool so the query has to try the other downgrade executor.
    auto* first_resource = first->get_memory_resource_of<Tier::HOST>();
    first_pool_pressure  = first->make_reservation_or_null(
      first->get_max_memory() - first_resource->get_total_allocated_bytes());
    REQUIRE(first_pool_pressure != nullptr);
  }

  REQUIRE_FALSE(connection.Query("SET enable_duckdb_fallback = false")->HasError());
  // Avoid allocating sort scratch from the same HOST pool the test fills.
  auto const query       = "SELECT i FROM (VALUES (20), (10), (40), (30)) t(i)";
  auto check_result_rows = [](duckdb::QueryResult& result) {
    INFO((result.HasError() ? result.GetError() : std::string{}));
    REQUIRE_FALSE(result.HasError());
    std::vector<int> rows;
    while (auto chunk = result.FetchRaw()) {
      for (duckdb::idx_t i = 0; i < chunk->size(); ++i) {
        rows.push_back(chunk->GetValue(0, i).GetValue<int>());
      }
    }
    std::ranges::sort(rows);
    CHECK(rows == std::vector{10, 20, 30, 40});
  };
  auto check_rows = [&] {
    const auto before = context->get_transparent_execution_stats();
    auto result       = connection.Query(query);
    check_result_rows(*result);
    CHECK(context->get_transparent_execution_stats().executions == before.executions + 1);
  };
  check_rows();

  SECTION("disposable cache blocks are reclaimed by admission")
  {
    std::string positioned_query;
    if (excess_cache) {
      REQUIRE_FALSE(connection.Query("SET disabled_optimizers = 'top_n'")->HasError());
      positioned_query = "SELECT i FROM (VALUES (0)";
      for (int i = 1; i < 20000; ++i) {
        positioned_query += ", (" + std::to_string(i) + ")";
      }
      positioned_query += ") t(i) ORDER BY i DESC LIMIT 18000 OFFSET 1";
      // Warm the pinned sort scratch before measuring live HOST allocation.
      REQUIRE_FALSE(connection.Query(positioned_query)->HasError());
    }
    auto* fs_cache = context->get_scan_manager().io_ctx()->cache();
    REQUIRE(fs_cache != nullptr);
    const auto chunk           = fs_cache->chunk_size();
    const auto non_cache_bytes = resource->get_total_allocated_bytes() - fs_cache->claimed_bytes();
    // Cache allocations can pass the reservation limit and fill the physical pool. A small
    // result then needs to reclaim the excess as well as its own staging block.
    // Leave physical space for cuDF's pinned scratch while still exceeding the limit.
    const auto cache_fill_target = excess_cache ? 480ull << 20 : host->get_max_memory();
    const auto chunks = (cache_fill_target - resource->get_total_allocated_bytes()) / chunk;
    REQUIRE(chunks > 1);
    auto object = std::make_shared<cucascade::io::rest::rest_io_object>(
      "result-staging-pressure", "unused", "unused", (chunks + 1) * chunk, "v1");
    std::vector<cache::cache_handle> handles;
    for (std::size_t i = 0; i < chunks; ++i) {
      const cucascade::io::byte_range range{static_cast<std::int64_t>(i * chunk),
                                            static_cast<std::int64_t>(chunk)};
      handles.push_back(cache::fs_cache_test_access::prepared_reclaim_handle(
        *fs_cache, *object, std::span{&range, 1}));
    }
    loading_hold protected_chunk(handles.front());
    auto protected_chunks = handles.front().chunks();
    handles.erase(handles.begin() + 1, handles.end());
    const auto claimed = fs_cache->claimed_bytes();
    if (excess_cache) {
      REQUIRE(resource->get_total_allocated_bytes() > host->get_max_memory() + 20 * block);
    }
    REQUIRE_FALSE(host->make_reservation_or_null(block));

    SECTION("the query succeeds and returns exactly its four rows")
    {
      if (excess_cache) {
        std::size_t reclaim_attempts = 0;
        sirius::pipeline::host_collection_test_access::before_retry(
          context->get_task_scheduler(), [&](const auto& state) {
            if (state.host_reservation) {
              reclaim_attempts = state.collection_retry->reclaim_attempts;
            }
          });
        check_rows();
        CHECK(reclaim_attempts == 1);
      } else {
        check_rows();
      }
    }

    SECTION("a rejected reclaim submission fails the query before retiring its result task")
    {
      auto& executor = context->get_downgrade_executor(hosts.front()->get_id());
      executor.pause();
      absl::Cleanup resume = [&] { executor.resume(); };
      auto result          = connection.Query(query);
      REQUIRE(result->HasError());
      INFO(result->GetError());
      CHECK(result->GetError().find("downgrade executor stopped accepting memory requests") !=
            std::string::npos);
      CHECK(context->get_query_lifecycle_registry().size() == 0);
      CHECK(fs_cache->claimed_bytes() == claimed);
      std::move(resume).Invoke();
      check_rows();
    }

    SECTION("interrupting a query waiting for reclamation releases its task")
    {
      struct reclaim_gate {
        std::promise<void> entered;
        std::promise<void> release;
        std::shared_future<void> released = release.get_future().share();
        std::atomic<bool> first{true};
      };
      auto gate    = std::make_shared<reclaim_gate>();
      auto entered = gate->entered.get_future();
      fs_cache->set_before_reclaim_claim_for_testing([gate](cache::cached_chunk const&) {
        if (gate->first.exchange(false)) {
          gate->entered.set_value();
          gate->released.wait();
        }
      });
      auto query_result = std::async(std::launch::async, [&] { return connection.Query(query); });
      absl::Cleanup unblock = [&] { gate->release.set_value(); };
      REQUIRE(entered.wait_for(5s) == std::future_status::ready);
      connection.Interrupt();
      auto& lifecycle = context->get_query_lifecycle_registry();
      REQUIRE(wait_until([&] {
        return std::ranges::any_of(lifecycle.diagnostics(), [](auto const& status) {
          return status.memory_waiters > 0 && !status.error.empty();
        });
      }));
      std::move(unblock).Invoke();
      REQUIRE(query_result.wait_for(5s) == std::future_status::ready);
      REQUIRE(query_result.get()->HasError());
      CHECK(lifecycle.size() == 0);
      check_rows();
    }

    if (!two_host_pools) {
      SECTION("interrupting after the HOST reservation handoff releases the reservation")
      {
        auto gate    = std::make_shared<collection_retry_gate>();
        auto entered = gate->entered.get_future();
        sirius::pipeline::host_collection_test_access::before_retry(context->get_task_scheduler(),
                                                                    [gate](const auto& state) {
                                                                      if (state.host_reservation) {
                                                                        gate->wait();
                                                                      }
                                                                    });
        auto query_result = std::async(std::launch::async, [&] { return connection.Query(query); });
        absl::Cleanup unblock = [&] { gate->release.set_value(); };
        REQUIRE(entered.wait_for(5s) == std::future_status::ready);
        CHECK(resource->get_total_allocated_bytes() ==
              non_cache_bytes + fs_cache->claimed_bytes() + block);
        connection.Interrupt();
        auto& lifecycle = context->get_query_lifecycle_registry();
        REQUIRE(wait_until([&] {
          return std::ranges::any_of(lifecycle.diagnostics(),
                                     [](auto const& status) { return !status.error.empty(); });
        }));
        std::move(unblock).Invoke();
        REQUIRE(query_result.wait_for(5s) == std::future_status::ready);
        CHECK(query_result.get()->HasError());
        CHECK(lifecycle.size() == 0);
        check_rows();
      }

      SECTION("a granted reservation is released if retry admission misses the deadline")
      {
        bool expired_grant = false;
        sirius::pipeline::host_collection_test_access::before_retry(
          context->get_task_scheduler(), [&](auto& state) {
            if (state.host_reservation && !expired_grant) {
              state.collection_retry->reclaim_deadline =
                decltype(state.collection_retry->reclaim_deadline)::min();
              expired_grant = true;
            }
          });
        auto result = connection.Query(query);
        REQUIRE(result->HasError());
        INFO(result->GetError());
        CHECK(result->GetError().find("HOST reclaim deadline expired") != std::string::npos);
        CHECK(expired_grant);
        CHECK(context->get_query_lifecycle_registry().size() == 0);
        CHECK(resource->get_total_allocated_bytes() == non_cache_bytes + fs_cache->claimed_bytes());
        check_rows();
      }

      SECTION("collection can resume above the GPU reservation limit")
      {
        auto* gpu = context->get_memory_manager().get_memory_space(Tier::GPU, 0);
        REQUIRE(gpu != nullptr);
        rmm::cuda_stream stream;
        auto gate    = std::make_shared<collection_retry_gate>();
        auto entered = gate->entered.get_future();
        sirius::pipeline::host_collection_test_access::before_retry(context->get_task_scheduler(),
                                                                    [gate](const auto& state) {
                                                                      if (state.host_reservation) {
                                                                        gate->wait();
                                                                      }
                                                                    });
        auto future = std::async(std::launch::async, [&] { return connection.Query(query); });
        absl::Cleanup unblock = [&] { gate->release.set_value(); };
        REQUIRE(entered.wait_for(5s) == std::future_status::ready);
        rmm::device_buffer gpu_pressure(
          gpu->get_max_memory() + 256, stream, gpu->get_default_allocator());
        stream.synchronize();
        REQUIRE_FALSE(gpu->make_reservation_or_null(0));
        std::move(unblock).Invoke();
        REQUIRE(future.wait_for(5s) == std::future_status::ready);
        auto result = future.get();
        check_result_rows(*result);
      }
    }
    if (excess_cache) {
      SECTION("projection output owns its GPU buffers before a HOST collection retry")
      {
        bool const mixed_projection = GENERATE(false, true);
        bool const interrupt        = GENERATE(false, true);
        CAPTURE(mixed_projection, interrupt);
        // A repeated reference is a non-identity passthrough projection. The other form has
        // both a passthrough column and an evaluated expression.
        auto const projection_query =
          mixed_projection ? "SELECT i, i + 1 FROM (VALUES (20), (10), (40), (30)) t(i)"
                           : "SELECT i, i FROM (VALUES (20), (10), (40), (30)) t(i)";
        auto gate       = std::make_shared<collection_retry_gate>();
        auto entered    = gate->entered.get_future();
        bool owns_table = false;
        sirius::pipeline::host_collection_test_access::before_retry(
          context->get_task_scheduler(), [&](const auto& state) {
            if (!state.host_reservation) { return; }
            auto const& input =
              dynamic_cast<const sirius::op::pipelineable_operator_data&>(*state._input_data);
            auto readers = input.get_read_only_batches();
            if (readers.size() == 1) {
              auto const* table = dynamic_cast<const cucascade::gpu_table_representation*>(
                readers.front().get_data());
              owns_table = table && table->owns_table();
            }
            gate->wait();
          });

        auto future =
          std::async(std::launch::async, [&] { return connection.Query(projection_query); });
        auto cancel_query     = cancel_query_on_exit(connection, future);
        absl::Cleanup unblock = [&] { gate->release.set_value(); };
        REQUIRE(entered.wait_for(5s) == std::future_status::ready);
        CHECK(owns_table);
        auto& lifecycle = context->get_query_lifecycle_registry();
        if (interrupt) {
          connection.Interrupt();
          REQUIRE(wait_until([&] {
            return std::ranges::any_of(lifecycle.diagnostics(),
                                       [](auto const& status) { return !status.error.empty(); });
          }));
        }
        std::move(unblock).Invoke();
        REQUIRE(future.wait_for(5s) == std::future_status::ready);
        auto result = future.get();
        if (interrupt) {
          CHECK(result->HasError());
          CHECK(lifecycle.size() == 0);
          check_rows();
        } else {
          INFO((result->HasError() ? result->GetError() : std::string{}));
          REQUIRE_FALSE(result->HasError());
          std::vector<int> rows;
          while (auto chunk = result->FetchRaw()) {
            for (duckdb::idx_t i = 0; i < chunk->size(); ++i) {
              auto value = chunk->GetValue(0, i).GetValue<int>();
              CHECK(chunk->GetValue(1, i).GetValue<int>() == value + (mixed_projection ? 1 : 0));
              rows.push_back(value);
            }
          }
          std::ranges::sort(rows);
          CHECK(rows == std::vector{10, 20, 30, 40});
        }
      }

      SECTION("positioned output retains its ORDER BY order through HOST retry")
      {
        std::vector<std::size_t> retried_positions;
        sirius::pipeline::host_collection_test_access::before_retry(
          context->get_task_scheduler(), [&](const auto& state) {
            auto const& input =
              dynamic_cast<const sirius::op::pipelineable_operator_data&>(*state._input_data);
            if (auto position = input.get_position()) { retried_positions.push_back(*position); }
          });
        auto gate = std::make_shared<collection_retry_gate>();
        fs_cache->set_before_reclaim_claim_for_testing(
          [gate](cache::cached_chunk const&) { gate->wait(); });
        auto future =
          std::async(std::launch::async, [&] { return connection.Query(positioned_query); });
        auto cancel_query     = cancel_query_on_exit(connection, future);
        absl::Cleanup unblock = [&] { gate->release.set_value(); };
        // Hold the first reclaim so several partitions have to wait for admission.
        auto& lifecycle = context->get_query_lifecycle_registry();
        REQUIRE(wait_until([&] {
          return std::ranges::any_of(lifecycle.diagnostics(),
                                     [](auto const& status) { return status.memory_waiters > 1; });
        }));
        std::move(unblock).Invoke();
        REQUIRE(future.wait_for(5s) == std::future_status::ready);
        auto result = future.get();
        INFO((result->HasError() ? result->GetError() : std::string{}));
        REQUIRE_FALSE(result->HasError());
        std::ranges::sort(retried_positions);
        auto distinct = std::ranges::unique(retried_positions);
        REQUIRE(std::distance(retried_positions.begin(), distinct.begin()) > 1);
        REQUIRE(result->RowCount() == 18000);
        int64_t expected = 19998;
        while (auto chunk = result->FetchRaw()) {
          for (std::size_t i = 0; i < chunk->size(); ++i) {
            REQUIRE(chunk->GetValue(0, i).GetValue<int64_t>() == expected--);
          }
        }
        CHECK(expected == 1998);
      }
    }

    CHECK(fs_cache->claimed_bytes() < claimed);
    auto* protected_buffer = protected_chunks->front();
    CHECK(protected_buffer->state.get_state() == cache::chunk_state::loading);
    CHECK(resource->get_total_allocated_bytes() == non_cache_bytes + fs_cache->claimed_bytes());
  }

  if (!two_host_pools) {
    SECTION("two collectors share the only staging block after a live reservation releases it")
    {
      const auto before = resource->get_total_allocated_bytes();
      auto pressure     = host->make_reservation_or_null(host->get_max_memory() - before - block);
      auto last_block   = host->make_reservation_or_null(block);
      REQUIRE(pressure != nullptr);
      REQUIRE(last_block != nullptr);
      duckdb::Connection second(*database);
      REQUIRE_FALSE(second.Query("SET enable_duckdb_fallback = false")->HasError());
      auto first_result  = std::async(std::launch::async, [&] { return connection.Query(query); });
      auto second_result = std::async(std::launch::async, [&] { return second.Query(query); });
      absl::Cleanup release_block = [&] { last_block.reset(); };
      auto& lifecycle             = context->get_query_lifecycle_registry();
      REQUIRE(wait_until([&] {
        return std::ranges::count_if(lifecycle.diagnostics(), [](auto const& status) {
                 return status.memory_waiters > 0;
               }) == 2;
      }));
      CHECK(first_result.wait_for(750ms) == std::future_status::timeout);
      CHECK(second_result.wait_for(0ms) == std::future_status::timeout);
      std::move(release_block).Invoke();
      for (auto* pending : {&first_result, &second_result}) {
        REQUIRE(pending->wait_for(5s) == std::future_status::ready);
        auto result = pending->get();
        check_result_rows(*result);
      }
      CHECK(resource->get_total_allocated_bytes() == host->get_max_memory() - block);
      pressure.reset();
      CHECK(resource->get_total_allocated_bytes() == before);
      CHECK(lifecycle.size() == 0);
    }
  }

  SECTION("genuine exhaustion retires the query and leaves the runtime reusable")
  {
    auto pressure = host->make_reservation_or_null(host->get_max_memory() -
                                                   resource->get_total_allocated_bytes());
    REQUIRE(pressure != nullptr);
    const auto accounted = resource->get_total_allocated_bytes();
    auto result          = connection.Query(query);
    REQUIRE(result->HasError());
    INFO(result->GetError());
    CHECK(result->GetError().find("Result collection could not reserve") != std::string::npos);
    CHECK(resource->get_total_allocated_bytes() == accounted);
    pressure.reset();
    check_rows();
  }
}

TEST_CASE("SiriusContext reset waits for a HOST reclaim in flight",
          "[downgrade_executor][fs_cache][reset_cache][isolated_context]")
{
  sirius_reset_env env;
  auto& executor = env.host_executor();
  // The disposed handle leaves the chunks resident, so the request's reclaim reaches them.
  env.populate().reset();
  auto* old_cache    = env.scans().io_ctx()->cache();
  auto const claimed = old_cache->claimed_bytes();

  // Shared with the hook by value: the cache, and so the hook, outlives this test's locals when
  // a REQUIRE unwinds early.
  struct hook_state {
    std::promise<void> entered;
    std::promise<void> release;
    std::shared_future<void> released = release.get_future().share();
    std::atomic<bool> first{true};
  };
  auto state   = std::make_shared<hook_state>();
  auto entered = state->entered.get_future();
  old_cache->set_before_reclaim_claim_for_testing([state](cache::cached_chunk const&) {
    if (!state->first.exchange(false)) { return; }
    state->entered.set_value();
    state->released.wait();
  });
  // Declared before the cleanup so that, on a failed REQUIRE, the hook is released before this
  // future's destructor waits for the reset (which waits for the hooked reclaim).
  std::future<void> reset;
  absl::Cleanup unblock = [&] {
    try {
      state->release.set_value();
    } catch (std::future_error const&) {
    }
  };

  auto request = executor.request_free_memory(claimed);
  REQUIRE(entered.wait_for(5s) == std::future_status::ready);
  reset = std::async(std::launch::async, [&] { env.context->reset_caches(); });
  // pause() joins the processing thread, which is inside the old cache's reclaim: the reset
  // must neither destroy that cache nor rebind the executor until the reclaim returns.
  REQUIRE(wait_until([&] { return executor.paused_for_testing(); }));
  CHECK(reset.wait_for(100ms) == std::future_status::timeout);
  CHECK(env.scans().io_ctx()->cache() == old_cache);

  std::move(unblock).Invoke();
  REQUIRE(request.wait_for(5s) == std::future_status::ready);
  CHECK(request.get() == claimed);
  REQUIRE(reset.wait_for(5s) == std::future_status::ready);
  REQUIRE_NOTHROW(reset.get());
  env.check_bound_to_current_cache();
}

TEST_CASE("SiriusContext reset resumes HOST reclaim when the cache rebuild fails",
          "[downgrade_executor][fs_cache][reset_cache][isolated_context]")
{
  sirius_reset_env env;
  auto& executor = env.host_executor();
  env.populate().reset();

  env.scans().fail_next_reset_for_testing(
    std::make_exception_ptr(std::runtime_error("injected cache rebuild failure")));
  CHECK_THROWS_WITH(env.context->reset_caches(), "injected cache rebuild failure");
  // The old cache is gone and none was built: the executor must be bound to nullptr, not left
  // pointing at the destroyed cache (ASan reports the use-after-free if it is).
  CHECK(env.scans().io_ctx()->cache() == nullptr);
  CHECK(env.context->get_runtime_health() == duckdb::SiriusContext::runtime_health::OK);
  CHECK(executor.request_free_memory_and_wait(1) == 0);

  // The executor was resumed: a successful reset rebinds it to the rebuilt cache.
  env.context->reset_caches();
  env.check_bound_to_current_cache();
}

TEST_CASE("SiriusContext reset latches the runtime unavailable when HOST reclaim cannot resume",
          "[downgrade_executor][fs_cache][reset_cache][isolated_context]")
{
  sirius_reset_env env;
  env.host_executor().fail_next_resume_for_testing(
    std::make_exception_ptr(std::runtime_error("injected resume failure")));
  CHECK_THROWS_WITH(env.context->reset_caches(), "injected resume failure");
  CHECK(env.context->get_runtime_health() == duckdb::SiriusContext::runtime_health::UNAVAILABLE);

  env.maintenance.reset();
  CHECK_THROWS_AS(
    duckdb::SiriusContext::SlotGuard(
      *env.context, *env.connection.context, sirius::exec::query_admission::access::maintenance),
    duckdb::SiriusRuntimeUnavailableException);
}
