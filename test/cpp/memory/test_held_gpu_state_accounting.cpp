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

// How the GPU allocator accounts for memory that outlives the task that allocated it, such as a
// hash table a join keeps across tasks. Sirius tracks reservations per thread by default, so the
// reservation a thread has attached decides who is charged for an allocation and who is credited
// for a free.

#include "memory/held_gpu_memory.hpp"

#include <rmm/cuda_stream.hpp>
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

#include <cuda/stream>

#include <catch.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>

#include <cstddef>
#include <memory>
#include <optional>

TEST_CASE("memory a task leaves behind is counted but owned by no reservation",
          "[memory][held_gpu_state]")
{
  using namespace cucascade::memory;
  constexpr std::size_t mib = 1U << 20;

  int device = -1;
  REQUIRE(cudaGetDevice(&device) == cudaSuccess);
  gpu_memory_space_config config;
  config.device_id              = device;
  config.memory_capacity        = 64 * mib;
  config.per_stream_reservation = false;  // per thread, as Sirius runs
  memory_space space{config};
  auto* allocator = space.get_memory_resource_as<reservation_aware_resource_adaptor>();
  REQUIRE(allocator != nullptr);
  rmm::cuda_stream stream;
  ::cuda::stream_ref const stream_ref{stream};

  // The build task: it allocates the kept state inside its own reservation and ends.
  std::optional<rmm::device_buffer> kept;
  REQUIRE(allocator->attach_reservation_to_tracker(stream_ref, space.make_reservation(2 * mib)));
  kept.emplace(mib, stream_ref, space.get_default_allocator());
  CHECK(allocator->get_allocated_bytes(stream_ref) == mib);
  CHECK(allocator->get_total_allocated_bytes() == 2 * mib);
  allocator->reset_stream_reservation(stream_ref);

  // The kept megabyte stays in the total, and no reservation holds it.
  CHECK(allocator->get_total_allocated_bytes() == mib);
  CHECK_FALSE(allocator->is_stream_tracked(stream_ref));

  SECTION("freed where no reservation is attached, the total drops at once")
  {
    kept.reset();
    CHECK(allocator->get_total_allocated_bytes() == 0);
  }

  SECTION("freed inside another task, the bytes go to that task's reservation")
  {
    REQUIRE(allocator->attach_reservation_to_tracker(stream_ref, space.make_reservation(4 * mib)));
    CHECK(allocator->get_total_allocated_bytes() == 5 * mib);
    kept.reset();
    // The free is credited to the attached reservation, which never held these bytes. The
    // total keeps counting them until that reservation is released.
    CHECK(allocator->get_total_allocated_bytes() == 5 * mib);
    allocator->reset_stream_reservation(stream_ref);
    CHECK(allocator->get_total_allocated_bytes() == 0);
  }

  SECTION("freed inside another task under an override, the total drops at once")
  {
    REQUIRE(allocator->attach_reservation_to_tracker(stream_ref, space.make_reservation(4 * mib)));
    {
      auto const uncharged = allocator->override_reservation(stream_ref, nullptr);
      kept.reset();
    }
    CHECK(allocator->get_total_allocated_bytes() == 4 * mib);
    CHECK(allocator->get_allocated_bytes(stream_ref) == 0);
    allocator->reset_stream_reservation(stream_ref);
    CHECK(allocator->get_total_allocated_bytes() == 0);
  }
}

TEST_CASE("memory held under an override is not charged to the task that allocates it",
          "[memory][held_gpu_state]")
{
  using namespace cucascade::memory;
  constexpr std::size_t mib = 1U << 20;

  int device = -1;
  REQUIRE(cudaGetDevice(&device) == cudaSuccess);
  gpu_memory_space_config config;
  config.device_id              = device;
  config.memory_capacity        = 64 * mib;
  config.per_stream_reservation = false;  // per thread, as Sirius runs
  memory_space space{config};
  auto* allocator = space.get_memory_resource_as<reservation_aware_resource_adaptor>();
  REQUIRE(allocator != nullptr);
  rmm::cuda_stream stream;
  ::cuda::stream_ref const stream_ref{stream};

  // The build task holds its own reservation, and allocates the kept state under a lease.
  std::optional<rmm::device_buffer> kept;
  REQUIRE(allocator->attach_reservation_to_tracker(stream_ref, space.make_reservation(2 * mib)));
  {
    auto const charged = allocator->override_reservation(stream_ref, space.make_reservation(mib));
    kept.emplace(mib, stream_ref, space.get_default_allocator());
  }
  CHECK(allocator->get_allocated_bytes(stream_ref) == 0);
  CHECK(allocator->get_peak_allocated_bytes(stream_ref) == 0);
  allocator->reset_stream_reservation(stream_ref);
  CHECK(allocator->get_total_allocated_bytes() == mib);

  {
    auto const uncharged = allocator->override_reservation(stream_ref, nullptr);
    kept.reset();
  }
  CHECK(allocator->get_total_allocated_bytes() == 0);
}

TEST_CASE("held_gpu_memory keeps held memory out of the tasks that allocate and free it",
          "[memory][held_gpu_state]")
{
  using namespace cucascade::memory;
  using sirius::memory::held_gpu_memory;
  constexpr std::size_t mib = 1U << 20;

  int device = -1;
  REQUIRE(cudaGetDevice(&device) == cudaSuccess);
  gpu_memory_space_config config;
  config.device_id              = device;
  config.memory_capacity        = 64 * mib;
  config.per_stream_reservation = false;  // per thread, as Sirius runs
  memory_space space{config};
  auto* allocator = space.get_memory_resource_as<reservation_aware_resource_adaptor>();
  REQUIRE(allocator != nullptr);
  rmm::cuda_stream stream;
  ::cuda::stream_ref const stream_ref{stream};

  std::optional<rmm::device_buffer> kept;
  REQUIRE(allocator->attach_reservation_to_tracker(stream_ref, space.make_reservation(2 * mib)));

  SECTION("a zero-byte lease is refused")
  {
    CHECK_FALSE(held_gpu_memory::try_charge(space, 0, stream_ref));
    allocator->reset_stream_reservation(stream_ref);
  }

  SECTION("a lease the space cannot reserve is refused, and the task is charged as before")
  {
    CHECK_FALSE(held_gpu_memory::try_charge(space, 128 * mib, stream_ref));
    kept.emplace(mib, stream_ref, space.get_default_allocator());
    CHECK(allocator->get_allocated_bytes(stream_ref) == mib);
    allocator->reset_stream_reservation(stream_ref);
    CHECK(allocator->get_total_allocated_bytes() == mib);
    {
      auto const release = held_gpu_memory::uncharged(space, stream_ref);
      kept.reset();
    }
    CHECK(allocator->get_total_allocated_bytes() == 0);
  }

  SECTION("a granted lease takes the charge, also when the estimate is too small")
  {
    auto const lease_bytes = GENERATE(std::size_t{1U << 20}, std::size_t{1U << 19});
    {
      auto const hold = held_gpu_memory::try_charge(space, lease_bytes, stream_ref);
      REQUIRE(hold);
      kept.emplace(mib, stream_ref, space.get_default_allocator());
    }
    CHECK(allocator->get_allocated_bytes(stream_ref) == 0);
    CHECK(allocator->get_peak_allocated_bytes(stream_ref) == 0);
    CHECK(allocator->get_total_allocated_bytes() == 3 * mib);
    allocator->reset_stream_reservation(stream_ref);
    CHECK(allocator->get_total_allocated_bytes() == mib);

    // A later task frees it without being credited for it.
    REQUIRE(allocator->attach_reservation_to_tracker(stream_ref, space.make_reservation(4 * mib)));
    {
      auto const release = held_gpu_memory::uncharged(space, stream_ref);
      kept.reset();
    }
    CHECK(allocator->get_total_allocated_bytes() == 4 * mib);
    allocator->reset_stream_reservation(stream_ref);
    CHECK(allocator->get_total_allocated_bytes() == 0);
  }
}

TEST_CASE("an exact lease takes the charge and refuses what it was not sized for",
          "[memory][held_gpu_state]")
{
  using namespace cucascade::memory;
  using sirius::memory::held_gpu_memory;
  constexpr std::size_t mib = 1U << 20;

  int device = -1;
  REQUIRE(cudaGetDevice(&device) == cudaSuccess);
  gpu_memory_space_config config;
  config.device_id              = device;
  config.memory_capacity        = 64 * mib;
  config.per_stream_reservation = false;  // per thread, as Sirius runs
  memory_space space{config};
  auto* allocator = space.get_memory_resource_as<reservation_aware_resource_adaptor>();
  REQUIRE(allocator != nullptr);
  rmm::cuda_stream stream;
  ::cuda::stream_ref const stream_ref{stream};
  std::optional<rmm::device_buffer> kept;

  SECTION("a zero-byte lease and one the space cannot reserve are refused")
  {
    CHECK_FALSE(held_gpu_memory::try_charge_exact(space, 0, stream_ref));
    CHECK_FALSE(held_gpu_memory::try_charge_exact(space, 128 * mib, stream_ref));
    CHECK(allocator->get_total_allocated_bytes() == 0);
  }

  SECTION("on a thread that runs no task, the thread is left with no reservation")
  {
    {
      auto const hold = held_gpu_memory::try_charge_exact(space, mib, stream_ref);
      REQUIRE(hold);
      kept.emplace(mib, stream_ref, space.get_default_allocator());
    }
    CHECK_FALSE(allocator->is_stream_tracked(stream_ref));
    CHECK(allocator->get_total_allocated_bytes() == mib);
    kept.reset();
    CHECK(allocator->get_total_allocated_bytes() == 0);
  }

  SECTION("inside a task, the lease is charged, the task is not, and the lease cannot be passed")
  {
    REQUIRE(allocator->attach_reservation_to_tracker(stream_ref, space.make_reservation(2 * mib)));
    {
      auto const hold = held_gpu_memory::try_charge_exact(space, mib, stream_ref);
      REQUIRE(hold);
      kept.emplace(mib, stream_ref, space.get_default_allocator());
      // The lease is full. `try_charge` would make this allocation; an exact lease refuses it,
      // although the task's own reservation has room.
      CHECK_THROWS_AS(rmm::device_buffer(1, stream_ref, space.get_default_allocator()),
                      rmm::out_of_memory);
    }
    CHECK(allocator->get_allocated_bytes(stream_ref) == 0);
    CHECK(allocator->get_peak_allocated_bytes(stream_ref) == 0);
    CHECK(allocator->get_total_allocated_bytes() == 3 * mib);
    allocator->reset_stream_reservation(stream_ref);
    CHECK(allocator->get_total_allocated_bytes() == mib);
    {
      auto const release = held_gpu_memory::uncharged(space, stream_ref);
      kept.reset();
    }
    CHECK(allocator->get_total_allocated_bytes() == 0);
  }
}
