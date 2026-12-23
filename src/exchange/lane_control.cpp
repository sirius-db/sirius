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

#include "exchange/lane_control.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>

namespace sirius::exchange {
namespace {

constexpr std::chrono::milliseconds half_second{500};
constexpr std::size_t halves_per_report = 10;
constexpr std::chrono::seconds idle_end{1};

}  // namespace

std::optional<lane_meter::report> lane_meter::add(clock::time_point now,
                                                  bool under_way,
                                                  std::span<lane_write_end const> ended)
{
  if (_busy) { _half += now - _last; }
  for (auto const& w : ended) {
    _half_bytes += w.bytes;
    _write_ms.push_back(w.took.count() * 1e3);
  }
  if (_half >= half_second) {
    _rates.push_back(static_cast<double>(_half_bytes) / 1e9 /
                     std::chrono::duration<double>(_half).count());
    _half       = {};
    _half_bytes = 0;
  }
  // _last stays at the end of the busy time while the lanes are idle.
  bool const idle = !_busy && !under_way && now - _last >= idle_end;
  if (_busy || under_way) { _last = now; }
  _busy = under_way;
  if (_rates.size() == halves_per_report || (idle && _rates.size() >= 2)) { return summarize(); }
  if (idle) {
    _rates.clear();
    _write_ms.clear();
    _half       = {};
    _half_bytes = 0;
  }
  return std::nullopt;
}

lane_meter::report lane_meter::summarize()
{
  auto const rates = std::exchange(_rates, {});
  auto times       = std::exchange(_write_ms, {});
  auto const mean  = [](std::vector<double> const& v) {
    return std::accumulate(v.begin(), v.end(), 0.0) / static_cast<double>(v.size());
  };
  report r;
  r.busy_seconds  = std::chrono::duration<double>(half_second).count() * rates.size();
  r.gb_per_second = mean(rates);
  double squares  = 0;
  for (std::size_t i = 1; i < rates.size(); ++i) {
    squares += (rates[i] - rates[i - 1]) * (rates[i] - rates[i - 1]);
  }
  if (r.gb_per_second > 0) {
    r.rate_error = std::sqrt(squares / 2 / static_cast<double>(rates.size() - 1)) / r.gb_per_second;
  }
  if (!times.empty()) {
    r.write_ms     = mean(times);
    auto const p95 = times.begin() + static_cast<std::ptrdiff_t>((times.size() - 1) * 95 / 100);
    std::nth_element(times.begin(), p95, times.end());
    r.write_ms_p95 = *p95;
  }
  return r;
}

}  // namespace sirius::exchange
