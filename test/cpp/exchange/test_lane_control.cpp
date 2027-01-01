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
#include "exchange/lane_control.hpp"

#include <chrono>
#include <cstddef>
#include <optional>
#include <vector>

namespace {

using namespace std::chrono_literals;
using sirius::exchange::lane_meter;
using sirius::exchange::lane_write_end;

/// Feeds a meter in steps of 10 ms.
struct feed {
  lane_meter meter;
  lane_meter::clock::time_point now{1h};
  std::optional<lane_meter::report> last;
  int reports = 0;

  /// @p bytes end in each step, and another write stays under way.
  void send(std::chrono::milliseconds time, std::size_t bytes)
  {
    for (auto t = 0ms; t < time; t += 10ms) {
      now += 10ms;
      std::vector<lane_write_end> const ended{{bytes, 4ms}};
      take(meter.add(now, true, ended));
    }
  }
  void pause(std::chrono::milliseconds time)
  {
    for (auto t = 0ms; t < time; t += 10ms) {
      now += 10ms;
      take(meter.add(now, false, {}));
    }
  }

 private:
  void take(std::optional<lane_meter::report> r)
  {
    if (!r) { return; }
    last = r;
    ++reports;
  }
};

}  // namespace

TEST_CASE("the lane meter reports the rate of five busy seconds", "[exchange][lane_control]")
{
  feed f;
  f.send(4900ms, 50'000'000);
  CHECK(f.reports == 0);
  f.send(200ms, 50'000'000);
  REQUIRE(f.reports == 1);
  CHECK(f.last->busy_seconds == Catch::Approx(5));
  CHECK(f.last->gb_per_second == Catch::Approx(5).epsilon(0.01));
  CHECK(f.last->rate_error < 0.01);
  CHECK(f.last->write_ms == Catch::Approx(4));
  CHECK(f.last->write_ms_p95 == Catch::Approx(4));
}

TEST_CASE("pauses of the query do not lower the measured rate", "[exchange][lane_control]")
{
  feed f;
  for (int i = 0; i < 30; ++i) {
    f.send(200ms, 50'000'000);
    f.pause(300ms);
  }
  REQUIRE(f.reports == 1);
  // The step in which each pause starts still counts as busy.
  CHECK(f.last->gb_per_second == Catch::Approx(5).epsilon(0.06));
}

TEST_CASE("the lane meter reports a short query once the lanes are idle",
          "[exchange][lane_control]")
{
  feed f;
  f.send(1500ms, 50'000'000);
  f.pause(900ms);
  CHECK(f.reports == 0);
  f.pause(200ms);
  REQUIRE(f.reports == 1);
  CHECK(f.last->busy_seconds == Catch::Approx(1.5).margin(0.51));

  // Too short to say anything, and not added to the next query's.
  f.send(400ms, 500'000'000);
  f.pause(2s);
  CHECK(f.reports == 1);
  f.send(5100ms, 50'000'000);
  REQUIRE(f.reports == 2);
  CHECK(f.last->gb_per_second == Catch::Approx(5).epsilon(0.01));
}

TEST_CASE("the rate error is that of one half second, and leaves a drift out",
          "[exchange][lane_control]")
{
  feed noisy;
  for (int i = 0; i < 5; ++i) {
    noisy.send(500ms, 45'000'000);
    noisy.send(500ms, 55'000'000);
  }
  noisy.send(20ms, 50'000'000);
  REQUIRE(noisy.reports == 1);
  // Neighbours differ by 20% of the mean: 0.2 / sqrt(2).
  CHECK(noisy.last->rate_error == Catch::Approx(0.141).margin(0.02));

  feed drift;
  for (int i = 0; i < 10; ++i) {
    drift.send(500ms, 40'000'000 + 2'000'000 * static_cast<std::size_t>(i));
  }
  drift.send(20ms, 60'000'000);
  REQUIRE(drift.reports == 1);
  CHECK(drift.last->rate_error < 0.05);
}
