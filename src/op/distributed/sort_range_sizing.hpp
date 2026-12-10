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

#include "exchange/messages.hpp"
#include "op/sort_range_count.hpp"

#include <algorithm>
#include <span>

namespace sirius::op {

inline exchange::input_size mean_sort_input(std::span<exchange::input_estimate const> inputs)
{
  if (inputs.empty()) { return {}; }
  // Each estimate fits uint64_t, but their sum can exceed it.
  __uint128_t bytes = 0;
  __uint128_t rows  = 0;
  exchange::input_size planner{};
  for (auto const& estimate : inputs) {
    bytes += estimate.local.bytes;
    rows += estimate.local.rows;
    planner.bytes = std::max(planner.bytes, estimate.planner.bytes);
    planner.rows  = std::max(planner.rows, estimate.planner.rows);
  }
  // A planner estimate covers all workers. Count it once, including when other
  // workers have finished and contributed their measured input.
  auto const mean = [world = inputs.size()](__uint128_t local, std::uint64_t global) {
    return static_cast<std::uint64_t>((std::max<__uint128_t>(local, global) + world - 1) / world);
  };
  return {mean(bytes, planner.bytes), mean(rows, planner.rows)};
}

// A sample row can stand for many incoming rows. Equal-key fractions can place
// several boundaries inside it, up to one partition per expected input row.
inline std::size_t received_sort_range_count(exchange::input_size input,
                                             std::size_t target_bytes,
                                             std::size_t local_parts)
{
  constexpr auto max_parts = static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max());
  auto const incoming = choose_sort_range_count(input.bytes, input.rows, target_bytes, input.rows);
  // Disjoint key ranges can send all of a heavy worker's input back to it.
  return std::min(max_parts, std::max(local_parts, incoming));
}

}  // namespace sirius::op
