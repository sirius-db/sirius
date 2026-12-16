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

/**
 * @file test_join_gather_map.cpp
 * @brief Unit tests for narrowing join index vectors to cuDF gather maps.
 */

#include "catch.hpp"
#include "op/join/gather_map.hpp"

#include <cudf/types.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/device_uvector.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

using sirius::op::join::as_gather_map;
using sirius::op::join::checked_gather_map_rows;
using sirius::op::join::max_gather_map_rows;

TEST_CASE("checked_gather_map_rows keeps counts within the cuDF row limit", "[join][gather_map]")
{
  CHECK(max_gather_map_rows ==
        static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()));
  CHECK(checked_gather_map_rows(0, "test") == 0);
  CHECK(checked_gather_map_rows(12345, "test") == 12345);
  CHECK(checked_gather_map_rows(max_gather_map_rows, "test") ==
        std::numeric_limits<cudf::size_type>::max());
}

TEST_CASE("checked_gather_map_rows rejects counts past the cuDF row limit", "[join][gather_map]")
{
  // Unchecked, 2^31 .. 2^32 - 1 narrows to a negative size and 2^32 and above wraps to a small
  // positive one, so a gather would silently drop rows. Every count past the limit must throw.
  constexpr std::uint64_t two_pow_31 = std::uint64_t{1} << 31;
  constexpr std::uint64_t two_pow_32 = std::uint64_t{1} << 32;
  for (std::uint64_t const rows : {max_gather_map_rows + 1,
                                   two_pow_31 + 13'416'352,   // 2'160'900'000, narrows negative
                                   two_pow_32,                // would wrap to 0
                                   two_pow_32 + 115'032'704,  // 4'410'000'000, wraps positive
                                   2 * two_pow_32 + 410'065'408}) {  // 9'000'000'000
    CAPTURE(rows);
    CHECK_THROWS_AS(checked_gather_map_rows(rows, "HASH_JOIN"), std::overflow_error);
  }
  CHECK_THROWS_WITH(checked_gather_map_rows(two_pow_32, "HASH_JOIN"),
                    Catch::Matchers::ContainsSubstring("HASH_JOIN") &&
                      Catch::Matchers::ContainsSubstring("4294967296") &&
                      Catch::Matchers::ContainsSubstring("row-count limit"));
}

TEST_CASE("as_gather_map views an index vector as an INT32 column", "[join][gather_map]")
{
  auto const stream = cudf::get_default_stream();
  rmm::device_uvector<cudf::size_type> indices(1000, stream);

  auto const map = as_gather_map(indices, "test");
  CHECK(map.type() == cudf::data_type(cudf::type_id::INT32));
  CHECK(map.size() == 1000);
  CHECK(map.head<cudf::size_type>() == indices.data());
  CHECK_FALSE(map.nullable());

  rmm::device_uvector<cudf::size_type> empty(0, stream);
  CHECK(as_gather_map(empty, "test").size() == 0);
}

TEST_CASE("as_gather_map preserves a borrowed subspan", "[join][gather_map]")
{
  std::array<cudf::size_type, 4> storage{};
  cudf::device_span<cudf::size_type const> const indices{storage.data() + 1, 2};
  auto const map = as_gather_map(indices, "test");
  CHECK(map.type() == cudf::data_type(cudf::type_id::INT32));
  CHECK(map.size() == 2);
  CHECK(map.head<cudf::size_type>() == storage.data() + 1);
  CHECK_FALSE(map.nullable());
  CHECK(as_gather_map(indices.first(0), "test").size() == 0);
}
