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

#include "op/partition/early_merge_schedule.hpp"

#include <catch.hpp>

using sirius::op::early_merge_schedule;

TEST_CASE("early merge waits until the partials pass the budget", "[early_merge][unit]")
{
  early_merge_schedule schedule(2, 100);
  schedule.on_arrival(0, 10, 40);
  schedule.on_arrival(1, 10, 59);
  CHECK_FALSE(schedule.claim());
  schedule.on_arrival(0, 1, 1);
  // The partition with the most new bytes comes first, and one merge is enough.
  REQUIRE(schedule.claim() == 1);
  schedule.on_taken(59);
  CHECK_FALSE(schedule.claim());
  schedule.on_merged(1, 10, 5, 30);
  CHECK_FALSE(schedule.claim());
  schedule.on_arrival(1, 1, 29);
  CHECK(schedule.claim() == 0);
}

TEST_CASE("early merge runs once per partition", "[early_merge][unit]")
{
  early_merge_schedule schedule(2, 100);
  schedule.on_arrival(1, 20, 100);
  REQUIRE(schedule.claim() == 1);
  // More rows arrive while the merge runs.
  schedule.on_arrival(1, 20, 200);
  CHECK_FALSE(schedule.claim());
  schedule.on_merged(1, 20, 5, 25);
  CHECK(schedule.claim() == 1);
}

TEST_CASE("early merge waits for as many rows as the last merge left", "[early_merge][unit]")
{
  early_merge_schedule schedule(1, 1);
  schedule.on_arrival(0, 1000, 1000);
  REQUIRE(schedule.claim() == 0);
  schedule.on_merged(0, 1000, 100, 100);
  schedule.on_arrival(0, 99, 99);
  CHECK_FALSE(schedule.claim());
  schedule.on_arrival(0, 1, 1);
  CHECK(schedule.claim() == 0);
}

TEST_CASE("early merge waits until the rows seen reach the estimated groups", "[early_merge][unit]")
{
  early_merge_schedule schedule(1, 1);
  schedule.on_arrival(0, 1000, 1000);
  REQUIRE(schedule.claim() == 0);
  // 100 repeats in 1000 rows: about 1000^2 / 200 = 5000 groups, so 4000 more rows.
  schedule.on_merged(0, 1000, 900, 900);
  schedule.on_arrival(0, 3999, 3999);
  CHECK_FALSE(schedule.claim());
  schedule.on_arrival(0, 1, 1);
  CHECK(schedule.claim() == 0);
}

TEST_CASE("early merge stops for all partitions once nearly every row is its own group",
          "[early_merge][unit]")
{
  early_merge_schedule schedule(2, 1);
  schedule.on_arrival(0, 1000, 1000);
  schedule.on_arrival(1, 1000, 999);
  REQUIRE(schedule.claim() == 0);
  REQUIRE(schedule.claim() == 1);
  schedule.on_merged(1, 1000, 500, 500);
  schedule.on_arrival(1, 1'000'000, 1'000'000);
  REQUIRE(schedule.claim() == 1);
  schedule.on_merged(1, 1'000'000, 500, 500);
  schedule.on_merged(0, 1000, 990, 990);
  for (std::size_t partition : {0, 1}) {
    schedule.on_arrival(partition, 1'000'000, 1'000'000);
  }
  CHECK_FALSE(schedule.claim());
}

TEST_CASE("early merge judges a merge by the rows it took", "[early_merge][unit]")
{
  early_merge_schedule schedule(1, 1);
  schedule.on_arrival(0, 1'000'000, 1'000'000);
  REQUIRE(schedule.claim() == 0);
  // The size cap left most rows in the queue. They were not merged, so they are no repeats.
  schedule.on_merged(0, 1000, 995, 995);
  schedule.on_arrival(0, 1'000'000, 1'000'000);
  CHECK_FALSE(schedule.claim());
}

TEST_CASE("early merge gives a released partition back", "[early_merge][unit]")
{
  early_merge_schedule schedule(1, 1);
  schedule.on_arrival(0, 1, 1);
  REQUIRE(schedule.claim() == 0);
  schedule.release(0);
  // Nothing new arrived: a claim here would repeat without end.
  CHECK_FALSE(schedule.claim());
  schedule.on_arrival(0, 1, 1);
  CHECK(schedule.claim() == 0);
  CHECK(schedule.merged().merges == 0);
}
