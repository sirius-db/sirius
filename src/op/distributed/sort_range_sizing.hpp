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
#include "memory/size_arithmetic.hpp"
#include "op/sort_range_count.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace sirius::op {

//! Whether the sender of @p input had not read all of its input: what it expects in all is then
//! the planner's estimate, which covers every worker.
inline bool has_planner_estimate(exchange::input_estimate const& input)
{
  return input.planner.rows > 0 || input.planner.bytes > 0;
}

//! The planner's estimate of every worker's input together, from the senders that sent one.
inline exchange::input_size planned_sort_input(std::span<exchange::input_estimate const> inputs)
{
  // The estimate covers all workers, so it counts once and is not added up. The senders' copies
  // of it differ all the same: each scaled the rows it had read to the planner's rows by its own
  // row width. Weighted by the rows each sender had read, they give the width of all those rows.
  // A weight is capped so that the sums below fit.
  constexpr std::uint64_t max_weight = std::numeric_limits<std::uint32_t>::max();
  __uint128_t bytes                  = 0;
  __uint128_t rows                   = 0;
  __uint128_t weight                 = 0;
  exchange::input_size largest{};
  for (auto const& estimate : inputs) {
    if (!has_planner_estimate(estimate)) { continue; }
    largest.bytes          = std::max(largest.bytes, estimate.planner.bytes);
    largest.rows           = std::max(largest.rows, estimate.planner.rows);
    __uint128_t const read = std::min(estimate.local.rows, max_weight);
    bytes += read * estimate.planner.bytes;
    rows += read * estimate.planner.rows;
    weight += read;
  }
  // No sender had read a row to weigh its estimate by.
  if (weight == 0) { return largest; }
  auto const mean = [weight](__uint128_t sum) {
    return static_cast<std::uint64_t>((sum + weight - 1) / weight);
  };
  return {mean(bytes), mean(rows)};
}

//! How the input of a distributed sort is shared among its workers.
struct sort_input_shares {
  //! An equal share of every worker's input: what the range exchange sends each worker.
  exchange::input_size mean{};
  //! Of what the planner expects beyond the input the workers counted, the share of each worker
  //! that had not read all of its input. Only those workers can still read it.
  exchange::input_size unread{};
};

inline sort_input_shares share_sort_input(std::span<exchange::input_estimate const> inputs)
{
  if (inputs.empty()) { return {}; }
  // Each estimate fits uint64_t, but their sum can exceed it.
  __uint128_t bytes      = 0;
  __uint128_t rows       = 0;
  std::size_t unfinished = 0;
  for (auto const& estimate : inputs) {
    bytes += estimate.local.bytes;
    rows += estimate.local.rows;
    if (has_planner_estimate(estimate)) { ++unfinished; }
  }
  auto const planned = planned_sort_input(inputs);
  auto const share   = [](__uint128_t sum, std::size_t among) {
    return static_cast<std::uint64_t>((sum + among - 1) / among);
  };
  auto const beyond = [](std::uint64_t expected, __uint128_t counted) {
    return expected > counted ? expected - counted : __uint128_t{0};
  };
  sort_input_shares shares;
  // The planner's estimate counts once, also when other workers have read all of their input
  // and sent what they measured.
  shares.mean = {share(std::max<__uint128_t>(bytes, planned.bytes), inputs.size()),
                 share(std::max<__uint128_t>(rows, planned.rows), inputs.size())};
  if (unfinished > 0) {
    shares.unread = {share(beyond(planned.bytes, bytes), unfinished),
                     share(beyond(planned.rows, rows), unfinished)};
  }
  return shares;
}

inline exchange::input_size mean_sort_input(std::span<exchange::input_estimate const> inputs)
{
  return share_sort_input(inputs).mean;
}

//! The input of the worker that sent @p own. A worker that had read all of its input sent what it
//! measured. Another has what it read so far and its share of what no worker has counted yet.
inline exchange::input_size own_sort_input(exchange::input_estimate const& own,
                                           sort_input_shares const& shares)
{
  if (!has_planner_estimate(own)) { return own.local; }
  return {memory::saturating_add(own.local.bytes, shares.unread.bytes),
          memory::saturating_add(own.local.rows, shares.unread.rows)};
}

//! The ranges that @p input asks for.
inline std::size_t sort_range_count_for(exchange::input_size input, std::size_t target_bytes)
{
  // A sample row can stand for many rows of the input. Equal-key fractions can place several
  // boundaries inside it, up to one range for each row of the input.
  return choose_sort_range_count(input.bytes, input.rows, target_bytes, input.rows);
}

inline std::size_t received_sort_range_count(exchange::input_size input,
                                             std::size_t target_bytes,
                                             std::size_t local_parts)
{
  constexpr auto max_parts = static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max());
  // Disjoint key ranges can send all of a heavy worker's input back to it.
  return std::min(max_parts, std::max(local_parts, sort_range_count_for(input, target_bytes)));
}

//! The ranges a worker of a distributed sort keeps.
struct own_sort_ranges {
  std::size_t parts = 1;
  //! The most of this worker's boundaries that can be one row of the global sample.
  std::size_t copies = 0;
};

/**
 * @brief Chooses how many ranges a worker of a distributed sort keeps.
 *
 * The count is the larger of the one for the worker's own input and the one for an equal share
 * of every worker's input, as long as the boundaries stay small.
 *
 * A boundary is a row of the global sample. A worker with more ranges than sample rows in its
 * part of the sample takes a row several times. Past the count that the rows of the input need,
 * the ranges are held to as many as keep the boundaries within the bytes of the global sample,
 * or of one range if that is more. A planner estimate far above the input, on wide keys, would
 * otherwise ask for more bytes of boundaries than the GPU holds.
 *
 * @param inputs Every worker's estimate of its input.
 * @param own This worker's estimate.
 * @param local_parts The ranges this worker's own sizing chose. Used when it had read all of its
 * input; otherwise its input is worked out from @p inputs.
 * @param target_bytes The bytes this worker wants in one range, 0 for no limit.
 * @param sample_bytes The bytes of the global sample.
 * @param sample_rows The rows of the global sample.
 * @param world The workers of the sort.
 */
inline own_sort_ranges size_own_sort_ranges(std::span<exchange::input_estimate const> inputs,
                                            exchange::input_estimate const& own,
                                            std::size_t local_parts,
                                            std::size_t target_bytes,
                                            std::size_t sample_bytes,
                                            std::size_t sample_rows,
                                            std::size_t world)
{
  constexpr auto max_parts = static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max());
  constexpr auto max_size  = std::numeric_limits<std::size_t>::max();
  auto const ceil_div      = [](std::size_t count, std::size_t divisor) {
    return count == 0 ? std::size_t{0} : 1 + (count - 1) / divisor;
  };
  auto const shares    = share_sort_input(inputs);
  auto const unread    = has_planner_estimate(own);
  auto const own_input = own_sort_input(own, shares);
  // The range exchange can send all of this worker's own input back to it.
  auto const own_parts = unread ? sort_range_count_for(own_input, target_bytes) : local_parts;
  auto const wanted    = received_sort_range_count(shares.mean, target_bytes, own_parts);

  // This worker's part of the global sample is its equal share of it. An exchange cut can
  // shorten that by less than one row.
  auto const share  = sample_rows / std::max<std::size_t>(1, world);
  auto const width  = share > 1 ? share - 1 : 1;
  auto const copies = [&](std::size_t count) {
    return count <= 1 ? std::size_t{0} : std::min(count - 1, ceil_div(count, width));
  };

  // The count the rows alone need is kept whatever the boundaries take: a range above cuDF's
  // row limit cannot be merged. So is the count a worker chose from its own measured input,
  // which its own sample bounds.
  auto const by_rows = [&](std::uint64_t rows) { return ceil_div(rows, max_sort_rows_per_range); };
  auto const needed =
    std::max(by_rows(shares.mean.rows), unread ? by_rows(own_input.rows) : local_parts);
  auto const most_copies =
    sample_bytes == 0 ? max_size : std::max<std::size_t>(1, target_bytes / sample_bytes);
  auto const most_parts =
    std::max(memory::saturating_add(most_copies, 1), memory::saturating_mul(most_copies, width));

  auto const parts =
    std::min(max_parts, std::max({std::size_t{1}, needed, std::min(wanted, most_parts)}));
  return {parts, copies(parts)};
}

}  // namespace sirius::op
