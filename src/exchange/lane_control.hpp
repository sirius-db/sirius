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

#pragma once

#include <chrono>
#include <cstddef>
#include <optional>
#include <span>
#include <vector>

namespace sirius::exchange {

/// A TCP lane write that ended: its bytes, and the time from its post to the peer's confirmation.
struct lane_write_end {
  std::size_t bytes{0};
  std::chrono::duration<double> took{};
};

/**
 * @brief Measures how fast a worker's TCP lanes send, for the log.
 *
 * It counts busy time only, the time with a write under way, so a query that pauses does not look
 * slow. Rates are taken over half seconds of it: how much they differ from one to the next says how
 * well a change of the lanes could be judged from them.
 */
class lane_meter {
 public:
  using clock = std::chrono::steady_clock;

  struct report {
    double busy_seconds{0};
    double gb_per_second{0};
    /// Standard error of one half-second rate, relative to the mean, from the differences between
    /// neighbours: a slow drift of the rate does not count.
    double rate_error{0};
    double write_ms{0};
    double write_ms_p95{0};
  };

  /// Takes the writes that ended since the last call, and whether others are still under way.
  /// @return a report after five busy seconds, or once the lanes have been idle for a second if
  ///         there is a second to report; shorter work is forgotten then.
  std::optional<report> add(clock::time_point now,
                            bool under_way,
                            std::span<lane_write_end const> ended);

 private:
  [[nodiscard]] report summarize();

  clock::time_point _last{};
  bool _busy{false};
  clock::duration _half{0};
  std::size_t _half_bytes{0};
  std::vector<double> _rates;
  std::vector<double> _write_ms;
};

}  // namespace sirius::exchange
