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
#include "memory/peer_islands.hpp"
#include "memory/pool_peer_access.hpp"

#include <rmm/mr/cuda_memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime_api.h>

#include <cucascade/memory/config.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using sirius::memory::islands_from_access;

/// The islands of `count` devices in which exactly the `linked` pairs have access both ways.
std::vector<std::uint8_t> islands_of(std::size_t count,
                                     std::initializer_list<std::pair<int, int>> linked)
{
  auto const access = std::make_unique<bool[]>(count * count);
  for (auto const [left, right] : linked) {
    access[left * count + right] = true;
    access[right * count + left] = true;
  }
  return islands_from_access(count, {access.get(), count * count});
}
}  // namespace

TEST_CASE("islands_from_access groups devices with mutual access", "[peer_islands]")
{
  using ids = std::vector<std::uint8_t>;
  CHECK(islands_of(0, {}).empty());
  CHECK(islands_of(1, {}) == ids{0});
  CHECK(islands_of(4, {}) == ids{0, 1, 2, 3});
  CHECK(islands_of(4, {{0, 1}, {2, 3}}) == ids{0, 0, 1, 1});
  CHECK(islands_of(4, {{0, 2}, {1, 3}}) == ids{0, 1, 0, 1});
  CHECK(islands_of(3, {{0, 1}}) == ids{0, 0, 1});
  CHECK(islands_of(3, {{1, 2}}) == ids{0, 1, 1});
  CHECK(islands_of(4, {{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}}) == ids{0, 0, 0, 0});
  // Not transitive: 0-1 and 1-2 without 0-2. Device 2 may not join {0, 1}.
  CHECK(islands_of(3, {{0, 1}, {1, 2}}) == ids{0, 0, 1});
  // A chain 0-1-2-3 is covered by its first and last link.
  CHECK(islands_of(4, {{0, 1}, {1, 2}, {2, 3}}) == ids{0, 0, 1, 1});
}

TEST_CASE("islands_from_access requires access in both directions", "[peer_islands]")
{
  std::size_t const count = 2;
  bool access[4]          = {false, true, false, false};
  CHECK(islands_from_access(count, access) == std::vector<std::uint8_t>{0, 1});
  access[2] = true;
  CHECK(islands_from_access(count, access) == std::vector<std::uint8_t>{0, 0});
  CHECK_THROWS_AS(islands_from_access(3, access), std::invalid_argument);

  auto const max_ids = islands_of(255, {});
  REQUIRE(max_ids.size() == 255);
  CHECK(max_ids.front() == 0);
  CHECK(max_ids.back() == 254);

  auto const too_many = std::make_unique<bool[]>(256 * 256);
  CHECK_THROWS_AS(islands_from_access(256, {too_many.get(), 256 * 256}), std::invalid_argument);

  CHECK(sirius::memory::peer_islands({}).empty());
  std::vector<cucascade::memory::memory_space const*> const too_many_spaces(256, nullptr);
  CHECK_THROWS_AS(sirius::memory::peer_islands(too_many_spaces), std::invalid_argument);
}

TEST_CASE("peer_islands agrees with the pool grants of the visible GPUs",
          "[peer_islands][multi_gpu]")
{
  int devices = 0;
  REQUIRE(cudaGetDeviceCount(&devices) == cudaSuccess);
  if (devices < 2) { SKIP("Requires at least two visible GPUs"); }

  std::vector<std::unique_ptr<cucascade::memory::memory_space>> owned;
  std::vector<cucascade::memory::memory_space const*> spaces;
  owned.reserve(static_cast<std::size_t>(devices));
  spaces.reserve(static_cast<std::size_t>(devices));
  for (int device = 0; device < devices; ++device) {
    cucascade::memory::gpu_memory_space_config config;
    config.device_id       = device;
    config.memory_capacity = 16ULL << 20;
    owned.push_back(std::make_unique<cucascade::memory::memory_space>(config));
    spaces.push_back(owned.back().get());
  }

  auto const ids    = sirius::memory::peer_islands(spaces);
  auto const count  = spaces.size();
  auto const access = std::make_unique<bool[]>(count * count);
  for (std::size_t owner = 0; owner < count; ++owner) {
    auto const* adaptor = spaces[owner]->get_memory_resource_of<cucascade::memory::Tier::GPU>();
    REQUIRE(adaptor != nullptr);
    auto const pool = adaptor->pool_handle();
    REQUIRE(pool != nullptr);
    for (std::size_t accessor = 0; accessor < count; ++accessor) {
      if (owner == accessor) {
        access[owner * count + accessor] = true;
        continue;
      }
      auto const accessor_device = spaces[accessor]->get_device_id();
      cudaMemLocation location{cudaMemLocationTypeDevice, accessor_device};
      cudaMemAccessFlags flags{};
      REQUIRE(cudaMemPoolGetAccess(&flags, pool, &location) == cudaSuccess);
      auto const granted = sirius::memory::try_grant_pool_access(*spaces[owner], accessor_device);
      CHECK((flags == cudaMemAccessFlagsProtReadWrite) == granted);
      access[owner * count + accessor] = granted;
    }
  }
  CHECK(ids == islands_from_access(count, {access.get(), count * count}));
  CHECK(sirius::memory::peer_islands(spaces) == ids);

  std::vector<cucascade::memory::memory_space const*> const reversed(spaces.rbegin(),
                                                                     spaces.rend());
  auto const reversed_access = std::make_unique<bool[]>(count * count);
  for (std::size_t owner = 0; owner < count; ++owner) {
    for (std::size_t accessor = 0; accessor < count; ++accessor) {
      reversed_access[owner * count + accessor] =
        access[(count - 1 - owner) * count + (count - 1 - accessor)];
    }
  }
  CHECK(sirius::memory::peer_islands(reversed) ==
        islands_from_access(count, {reversed_access.get(), count * count}));

  cucascade::memory::gpu_memory_space_config unpooled_config;
  unpooled_config.device_id       = 0;
  unpooled_config.memory_capacity = 16ULL << 20;
  unpooled_config.mr_factory_fn   = [](int, std::size_t) {
    return ::cuda::mr::any_device_resource{rmm::mr::cuda_memory_resource{}};
  };
  cucascade::memory::memory_space const unpooled{unpooled_config};
  CHECK(sirius::memory::peer_islands(std::array<cucascade::memory::memory_space const*, 2>{
          &unpooled, spaces[1]}) == std::vector<std::uint8_t>{0, 1});
}
