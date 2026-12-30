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
#include "memory/runtime_event_pool.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"

#include <cuda_runtime_api.h>

#include <cucascade/memory/config.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <atomic>
#include <condition_variable>
#include <exception>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

cucascade::memory::memory_space make_gpu_space(int device_id)
{
  cucascade::memory::gpu_memory_space_config config;
  config.device_id       = device_id;
  config.memory_capacity = 16ULL << 20;
  return cucascade::memory::memory_space{config};
}

}  // namespace

TEST_CASE("runtime_event_pool recycles timing-disabled CUDA events across leases",
          "[runtime_event_pool]")
{
  int devices = 0;
  REQUIRE(cudaGetDeviceCount(&devices) == cudaSuccess);
  if (devices < 1) { SKIP("Requires at least one visible GPU"); }

  auto const space = make_gpu_space(0);
  auto reg         = sirius::memory::runtime_event_pool::install(space);

  cudaEvent_t first_handle{nullptr};
  {
    auto lease = sirius::memory::runtime_event_pool::acquire(space);
    REQUIRE(static_cast<bool>(lease));
    REQUIRE(lease.get() != nullptr);
    CHECK(lease.device_id() == 0);
    first_handle = lease.get();

    REQUIRE(cudaSetDevice(0) == cudaSuccess);
    REQUIRE(cudaEventRecord(lease.get(), nullptr) == cudaSuccess);
    REQUIRE(cudaEventSynchronize(lease.get()) == cudaSuccess);

    // Timing-disabled events reject elapsed-time queries.
    float elapsed_ms = 0.0f;
    CHECK(cudaEventElapsedTime(&elapsed_ms, lease.get(), lease.get()) ==
          cudaErrorInvalidResourceHandle);
    (void)cudaGetLastError();
  }

  // Re-acquiring after release returns the recycled handle.
  {
    auto recycled = sirius::memory::runtime_event_pool::acquire(space);
    REQUIRE(static_cast<bool>(recycled));
    CHECK(recycled.get() == first_handle);
    CHECK(recycled.device_id() == 0);

    // A second simultaneous lease allocates a distinct event handle.
    auto second = sirius::memory::runtime_event_pool::acquire(space);
    REQUIRE(static_cast<bool>(second));
    CHECK(second.get() != nullptr);
    CHECK(second.get() != recycled.get());
    std::set<cudaEvent_t> const expected{recycled.get(), second.get()};

    recycled.reset();
    second.reset();

    auto again_a = sirius::memory::runtime_event_pool::acquire(space);
    auto again_b = sirius::memory::runtime_event_pool::acquire(space);
    CHECK(std::set<cudaEvent_t>{again_a.get(), again_b.get()} == expected);
  }
}

TEST_CASE("runtime_event_pool falls back to unpooled events when unregistered",
          "[runtime_event_pool]")
{
  int devices = 0;
  REQUIRE(cudaGetDeviceCount(&devices) == cudaSuccess);
  if (devices < 1) { SKIP("Requires at least one visible GPU"); }

  auto const space = make_gpu_space(0);
  {
    auto lease = sirius::memory::runtime_event_pool::acquire(space);
    REQUIRE(static_cast<bool>(lease));
    REQUIRE(lease.get() != nullptr);
    CHECK(static_cast<cudaEvent_t>(lease) == lease.get());
    CHECK(lease.device_id() == 0);

    REQUIRE(cudaSetDevice(0) == cudaSuccess);
    REQUIRE(cudaEventRecord(lease.get(), nullptr) == cudaSuccess);
    REQUIRE(cudaEventSynchronize(lease.get()) == cudaSuccess);

    float elapsed_ms = 0.0f;
    CHECK(cudaEventElapsedTime(&elapsed_ms, lease.get(), lease.get()) ==
          cudaErrorInvalidResourceHandle);
    (void)cudaGetLastError();
  }

  // Installing and then resetting returns the space to unpooled fallback cleanly.
  auto reg = sirius::memory::runtime_event_pool::install(space);
  {
    auto pooled = sirius::memory::runtime_event_pool::acquire(space);
    REQUIRE(static_cast<bool>(pooled));
  }
  reg.reset();
  reg.reset();  // Idempotent reset.

  auto fallback = sirius::memory::runtime_event_pool::acquire(space);
  REQUIRE(static_cast<bool>(fallback));
  CHECK(fallback.device_id() == 0);
  REQUIRE(cudaEventRecord(fallback.get(), nullptr) == cudaSuccess);
  REQUIRE(cudaEventSynchronize(fallback.get()) == cudaSuccess);
}

TEST_CASE("runtime_event_pool lease and registration move semantics and teardown safety",
          "[runtime_event_pool]")
{
  int devices = 0;
  REQUIRE(cudaGetDeviceCount(&devices) == cudaSuccess);
  if (devices < 1) { SKIP("Requires at least one visible GPU"); }

  auto const space = make_gpu_space(0);

  // Default-constructed lease is empty and safe to reset.
  sirius::memory::runtime_event_pool::lease empty_lease;
  CHECK_FALSE(static_cast<bool>(empty_lease));
  CHECK(empty_lease.get() == nullptr);
  CHECK(empty_lease.device_id() == -1);
  empty_lease.reset();

  // Registration move construction and replacement safety: resetting an older
  // registration must not clobber a newer one installed at the same address.
  auto reg1       = sirius::memory::runtime_event_pool::install(space);
  auto reg1_moved = std::move(reg1);
  auto reg2       = sirius::memory::runtime_event_pool::install(space);
  reg1_moved.reset();

  cudaEvent_t handle_a{nullptr};
  cudaEvent_t handle_b{nullptr};
  {
    auto lease_a = sirius::memory::runtime_event_pool::acquire(space);
    auto lease_b = sirius::memory::runtime_event_pool::acquire(space);
    handle_a     = lease_a.get();
    handle_b     = lease_b.get();
    REQUIRE(handle_a != nullptr);
    REQUIRE(handle_b != nullptr);
    REQUIRE(handle_a != handle_b);

    // Move-construct leaves source empty.
    auto moved_a = std::move(lease_a);
    CHECK_FALSE(static_cast<bool>(lease_a));
    CHECK(lease_a.get() == nullptr);
    CHECK(lease_a.device_id() == -1);
    CHECK(moved_a.get() == handle_a);

    // Move-assign onto an active lease returns the overwritten handle to the pool.
    moved_a = std::move(lease_b);
    CHECK_FALSE(static_cast<bool>(lease_b));
    CHECK(moved_a.get() == handle_b);

    // The overwritten handle_a is back in reg2's pool (proving reg1_moved.reset()
    // did not erase reg2).
    auto recycled_a = sirius::memory::runtime_event_pool::acquire(space);
    CHECK(recycled_a.get() == handle_a);

    // Self move-assignment is a no-op.
    auto* self = &moved_a;
    moved_a    = std::move(*self);
    CHECK(moved_a.get() == handle_b);
  }

  // A lease held across registration reset (or quarantined on unjoined_gpu_work)
  // remains valid and is never returned to a replacement pool, while idle cached
  // events in the reset registration are drained cleanly.
  auto held_across_reset = std::make_unique<sirius::memory::runtime_event_pool::lease>(
    sirius::memory::runtime_event_pool::acquire(space));
  cudaEvent_t const held_handle = held_across_reset->get();
  reg2.reset();

  REQUIRE(cudaSetDevice(0) == cudaSuccess);
  REQUIRE(cudaEventRecord(held_handle, nullptr) == cudaSuccess);
  REQUIRE(cudaEventSynchronize(held_handle) == cudaSuccess);

  // Installing a fresh pool while held_across_reset is still alive never hands out held_handle.
  auto reg3 = sirius::memory::runtime_event_pool::install(space);
  {
    auto fresh = sirius::memory::runtime_event_pool::acquire(space);
    CHECK(fresh.get() != nullptr);
    CHECK(fresh.get() != held_handle);
  }
  // Destroying held_across_reset after reg2 was drained destroys its event safely without
  // re-entering reg3's pool.
  held_across_reset.reset();
}

TEST_CASE("runtime_event_pool supports concurrent multi-threaded acquire and release",
          "[runtime_event_pool]")
{
  int devices = 0;
  REQUIRE(cudaGetDeviceCount(&devices) == cudaSuccess);
  if (devices < 1) { SKIP("Requires at least one visible GPU"); }

  auto const space = make_gpu_space(0);
  auto reg         = sirius::memory::runtime_event_pool::install(space);

  constexpr int num_threads          = 8;
  constexpr int iterations           = 200;
  constexpr std::size_t batch_leases = 4;

  std::mutex gate_mutex;
  std::condition_variable gate_cv;
  bool release_workers = false;
  bool abort_workers   = false;

  std::mutex active_mutex;
  std::unordered_set<cudaEvent_t> active_handles;
  std::atomic<bool> duplicate_observed{false};
  std::atomic<bool> cuda_failed{false};
  std::vector<std::string> worker_errors(static_cast<std::size_t>(num_threads));

  {
    std::vector<std::jthread> workers;
    workers.reserve(num_threads);
    // Destroyed before `workers` so partial thread-creation failure unblocks started workers
    // before `std::jthread` joins them.
    struct gate_unblocker {
      std::mutex& mu;
      std::condition_variable& cv;
      bool& release;
      bool& abort;
      ~gate_unblocker() noexcept
      {
        {
          std::lock_guard lock{mu};
          if (!release) { abort = true; }
        }
        cv.notify_all();
      }
    } unblocker{gate_mutex, gate_cv, release_workers, abort_workers};

    for (int t = 0; t < num_threads; ++t) {
      workers.emplace_back([&, t] {
        {
          std::unique_lock lock{gate_mutex};
          gate_cv.wait(lock, [&] { return release_workers || abort_workers; });
          if (abort_workers) { return; }
        }
        try {
          for (int iter = 0; iter < iterations; ++iter) {
            std::vector<sirius::memory::runtime_event_pool::lease> batch;
            batch.reserve(batch_leases);
            for (std::size_t k = 0; k < batch_leases; ++k) {
              batch.push_back(sirius::memory::runtime_event_pool::acquire(space));
            }
            struct active_cleanup {
              std::mutex& mu;
              std::unordered_set<cudaEvent_t>& handles;
              std::vector<sirius::memory::runtime_event_pool::lease> const& leases;
              ~active_cleanup() noexcept
              {
                std::lock_guard lock{mu};
                for (auto const& l : leases) {
                  if (l) { handles.erase(l.get()); }
                }
              }
            } cleanup{active_mutex, active_handles, batch};
            {
              std::lock_guard lock{active_mutex};
              for (auto const& l : batch) {
                if (!l || !active_handles.insert(l.get()).second) {
                  duplicate_observed.store(true, std::memory_order_relaxed);
                }
              }
            }
            // Exercise the event handle periodically on the GPU.
            if ((iter & 31) == 0) {
              if (cudaEventQuery(batch.front().get()) != cudaSuccess) {
                cuda_failed.store(true, std::memory_order_relaxed);
              }
            }
          }
        } catch (std::exception const& error) {
          worker_errors[static_cast<std::size_t>(t)] = error.what();
        } catch (...) {
          worker_errors[static_cast<std::size_t>(t)] = "unknown worker exception";
        }
      });
    }
    {
      std::lock_guard lock{gate_mutex};
      release_workers = true;
    }
    gate_cv.notify_all();
  }

  for (auto const& err : worker_errors) {
    CHECK(err.empty());
  }
  CHECK_FALSE(duplicate_observed.load());
  CHECK_FALSE(cuda_failed.load());
  CHECK(active_handles.empty());
}

TEST_CASE("runtime_event_pool preserves caller device across multi-GPU acquire and teardown",
          "[runtime_event_pool][multi_gpu]")
{
  int devices = 0;
  REQUIRE(cudaGetDeviceCount(&devices) == cudaSuccess);
  if (devices < 2) { SKIP("Requires at least two visible GPUs"); }

  auto const space0 = make_gpu_space(0);
  auto const space1 = make_gpu_space(1);

  int original_device = -1;
  REQUIRE(cudaGetDevice(&original_device) == cudaSuccess);

  // Unpooled fallback on GPU 1 while GPU 0 is current must restore GPU 0 on acquire and destroy.
  REQUIRE(cudaSetDevice(0) == cudaSuccess);
  {
    auto unpooled1 = sirius::memory::runtime_event_pool::acquire(space1);
    CHECK(unpooled1.device_id() == 1);
    int current = -1;
    REQUIRE(cudaGetDevice(&current) == cudaSuccess);
    CHECK(current == 0);
  }
  {
    int current = -1;
    REQUIRE(cudaGetDevice(&current) == cudaSuccess);
    CHECK(current == 0);
  }

  // Pooled events on GPU 0 and GPU 1 remain isolated per space and restore current device on drain.
  {
    auto reg0 = sirius::memory::runtime_event_pool::install(space0);
    auto reg1 = sirius::memory::runtime_event_pool::install(space1);

    cudaEvent_t ev0{nullptr};
    cudaEvent_t ev1{nullptr};
    {
      auto l0 = sirius::memory::runtime_event_pool::acquire(space0);
      auto l1 = sirius::memory::runtime_event_pool::acquire(space1);
      ev0     = l0.get();
      ev1     = l1.get();
      CHECK(ev0 != ev1);
      CHECK(l0.device_id() == 0);
      CHECK(l1.device_id() == 1);
      int current = -1;
      REQUIRE(cudaGetDevice(&current) == cudaSuccess);
      CHECK(current == 0);
    }

    auto l0_again = sirius::memory::runtime_event_pool::acquire(space0);
    auto l1_again = sirius::memory::runtime_event_pool::acquire(space1);
    CHECK(l0_again.get() == ev0);
    CHECK(l1_again.get() == ev1);
    l0_again.reset();
    l1_again.reset();

    // Drain GPU 1's pool while GPU 0 is current; GPU 0 must remain current.
    reg1.reset();
    int current = -1;
    REQUIRE(cudaGetDevice(&current) == cudaSuccess);
    CHECK(current == 0);
  }

  REQUIRE(cudaSetDevice(original_device) == cudaSuccess);
}

TEST_CASE("sirius_memory_reservation_manager installs and drains runtime_event_pool per GPU space",
          "[runtime_event_pool]")
{
  int devices = 0;
  REQUIRE(cudaGetDeviceCount(&devices) == cudaSuccess);
  if (devices < 1) { SKIP("Requires at least one visible GPU"); }

  int const num_gpus = devices >= 2 ? 2 : 1;
  std::vector<cucascade::memory::memory_space_config> configs;
  configs.reserve(static_cast<std::size_t>(num_gpus));
  for (int d = 0; d < num_gpus; ++d) {
    cucascade::memory::gpu_memory_space_config cfg;
    cfg.device_id       = d;
    cfg.memory_capacity = 32ULL << 20;
    configs.emplace_back(cfg);
  }

  int original_device = -1;
  REQUIRE(cudaGetDevice(&original_device) == cudaSuccess);
  REQUIRE(cudaSetDevice(0) == cudaSuccess);

  sirius::memory::runtime_event_pool::lease survivor;
  {
    sirius::memory::sirius_memory_reservation_manager manager{configs};
    auto const gpu_spaces = manager.get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
    REQUIRE(static_cast<int>(gpu_spaces.size()) == num_gpus);

    for (auto const* space : gpu_spaces) {
      cudaEvent_t first_handle{nullptr};
      {
        auto lease   = sirius::memory::runtime_event_pool::acquire(*space);
        first_handle = lease.get();
        REQUIRE(first_handle != nullptr);
        CHECK(lease.device_id() == space->get_device_id());
      }
      // Manager must have installed a pool for each GPU space, so the handle recycles.
      auto recycled = sirius::memory::runtime_event_pool::acquire(*space);
      CHECK(recycled.get() == first_handle);
    }

    // Hold one lease across manager destruction to verify teardown drains idle events cleanly
    // while leaving active leases valid until they are released.
    survivor = sirius::memory::runtime_event_pool::acquire(*gpu_spaces.front());
    REQUIRE(static_cast<bool>(survivor));
  }

  int current_after_teardown = -1;
  REQUIRE(cudaGetDevice(&current_after_teardown) == cudaSuccess);
  CHECK(current_after_teardown == 0);

  REQUIRE(cudaEventRecord(survivor.get(), nullptr) == cudaSuccess);
  REQUIRE(cudaEventSynchronize(survivor.get()) == cudaSuccess);
  survivor.reset();

  REQUIRE(cudaSetDevice(original_device) == cudaSuccess);
}

TEST_CASE("runtime_event_pool enforces max_cached_events cap and leaves clean CUDA error state",
          "[runtime_event_pool]")
{
  int devices = 0;
  REQUIRE(cudaGetDeviceCount(&devices) == cudaSuccess);
  if (devices < 1) { SKIP("Requires at least one visible GPU"); }

  auto const space = make_gpu_space(0);
  auto reg         = sirius::memory::runtime_event_pool::install(space);

  constexpr std::size_t k_cap    = sirius::memory::runtime_event_pool::max_cached_events;
  constexpr std::size_t k_excess = 16;

  std::vector<sirius::memory::runtime_event_pool::lease> leases;
  leases.reserve(k_cap + k_excess);
  for (std::size_t i = 0; i < k_cap + k_excess; ++i) {
    leases.push_back(sirius::memory::runtime_event_pool::acquire(space));
    REQUIRE(static_cast<bool>(leases.back()));
  }

  // Return the first k_cap events so they fill free_events_ up to the cap.
  std::unordered_set<cudaEvent_t> cached_handles;
  cached_handles.reserve(k_cap);
  for (std::size_t i = 0; i < k_cap; ++i) {
    cached_handles.insert(leases[i].get());
    leases[i].reset();
  }
  REQUIRE(cached_handles.size() == k_cap);

  // Return the excess events: the pool is at capacity, so they must be destroyed rather than
  // pushed onto the LIFO free list.
  for (std::size_t i = k_cap; i < k_cap + k_excess; ++i) {
    leases[i].reset();
  }
  leases.clear();

  // Re-acquiring k_cap leases must pop exclusively the k_cap retained handles (proving the excess
  // handles were not cached on top of the LIFO stack).
  std::vector<sirius::memory::runtime_event_pool::lease> reacquired;
  reacquired.reserve(k_cap);
  std::unordered_set<cudaEvent_t> reacquired_handles;
  reacquired_handles.reserve(k_cap);
  for (std::size_t i = 0; i < k_cap; ++i) {
    reacquired.push_back(sirius::memory::runtime_event_pool::acquire(space));
    reacquired_handles.insert(reacquired.back().get());
  }
  CHECK(reacquired_handles == cached_handles);

  reacquired.clear();
  reg.reset();
  CHECK(cudaGetLastError() == cudaSuccess);
}
