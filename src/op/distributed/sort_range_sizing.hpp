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

/**
 * @brief The bytes of @p rows rows of the sender of @p estimate, shared among @p among.
 *
 * At the width of the rows the sender had read. A sender that had read none is taken at the
 * width of its planner estimate. The result is rounded up and stops at the largest uint64_t.
 */
inline std::uint64_t sort_bytes_at_width(exchange::input_estimate const& estimate,
                                         std::uint64_t rows,
                                         std::size_t among = 1)
{
  auto const& observed = estimate.local.rows > 0 ? estimate.local : estimate.planner;
  if (observed.rows == 0 || among == 0) { return 0; }
  // Two 64-bit factors each: neither product can overflow.
  auto const product   = static_cast<__uint128_t>(rows) * observed.bytes;
  auto const per       = static_cast<__uint128_t>(among) * observed.rows;
  auto const scaled    = product / per + (product % per == 0 ? 0 : 1);
  constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
  return scaled > limit ? limit : static_cast<std::uint64_t>(scaled);
}

//! How the input of a distributed sort is shared among its workers.
struct sort_input_shares {
  //! An equal share of every worker's input: what the range exchange sends each worker.
  exchange::input_size mean{};
  //! Of the rows the planner expects beyond those the workers counted, the share of each worker
  //! that had not read all of its input. Only those workers can still read them.
  std::uint64_t unread_rows = 0;
};

/**
 * @brief Works out every worker's input together from the estimates the workers sent.
 *
 * A worker that had read all of its input sent what it measured. Another sent the rows it had
 * read and the planner's rows, which cover every worker and so count once. The rows the planner
 * expects beyond the counted ones are shared equally among the workers still reading, and each
 * share is taken at that worker's own row width. A sender's width is not weighed by the rows it
 * had read: a sample is cut off by bytes, so a sender with narrow rows has read more of them.
 */
inline sort_input_shares share_sort_input(std::span<exchange::input_estimate const> inputs)
{
  if (inputs.empty()) { return {}; }
  // Each estimate fits uint64_t, but their sum can exceed it.
  __uint128_t bytes          = 0;
  __uint128_t rows           = 0;
  std::uint64_t planned_rows = 0;
  // A planner estimate that came with no rows cannot be shared out by rows. It counts once.
  std::uint64_t rowless_bytes = 0;
  std::size_t unfinished      = 0;
  for (auto const& estimate : inputs) {
    bytes += estimate.local.bytes;
    rows += estimate.local.rows;
    if (!has_planner_estimate(estimate)) { continue; }
    ++unfinished;
    planned_rows = std::max(planned_rows, estimate.planner.rows);
    if (estimate.planner.rows == 0) {
      rowless_bytes = std::max(rowless_bytes, estimate.planner.bytes);
    }
  }
  sort_input_shares shares;
  if (planned_rows > rows) {
    auto const unread  = static_cast<std::uint64_t>(planned_rows - rows);
    shares.unread_rows = 1 + (unread - 1) / unfinished;
    rows               = planned_rows;
    for (auto const& estimate : inputs) {
      if (has_planner_estimate(estimate)) {
        bytes += sort_bytes_at_width(estimate, unread, unfinished);
      }
    }
  }
  bytes            = std::max<__uint128_t>(bytes, rowless_bytes);
  auto const share = [world = inputs.size()](__uint128_t sum) {
    return static_cast<std::uint64_t>((sum + world - 1) / world);
  };
  shares.mean = {share(bytes), share(rows)};
  return shares;
}

inline exchange::input_size mean_sort_input(std::span<exchange::input_estimate const> inputs)
{
  return share_sort_input(inputs).mean;
}

//! The input of the worker that sent @p own. A worker that had read all of its input sent what it
//! measured. Another has the rows it had read and its share of the rows no worker has counted
//! yet, at its own row width.
inline exchange::input_size own_sort_input(exchange::input_estimate const& own,
                                           sort_input_shares const& shares)
{
  if (!has_planner_estimate(own)) { return own.local; }
  return {memory::saturating_add(own.local.bytes, sort_bytes_at_width(own, shares.unread_rows)),
          memory::saturating_add(own.local.rows, shares.unread_rows)};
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
 * part of the sample takes a row several times. So the ranges are held to as many as take each
 * of those rows once, or as often as fits the bytes of one range if that is more. Wide keys
 * would otherwise ask for more bytes of boundaries than the GPU holds: with a planner estimate
 * far above the input, or with a measured input whose sample was thinned to a few rows.
 *
 * The count that the rows alone need is kept whatever the boundaries take: a range above cuDF's
 * row limit cannot be merged.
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

  // What the rows alone need. A worker that had read all of its input chose local_parts with
  // its own sample's rows as a limit, which stays one here.
  auto const by_rows = [&](std::uint64_t rows) { return ceil_div(rows, max_sort_rows_per_range); };
  auto const own_needed =
    unread ? by_rows(own_input.rows) : std::min(local_parts, by_rows(own_input.rows));
  auto const needed = std::max(by_rows(shares.mean.rows), own_needed);

  // This worker's part of the global sample is its equal share of it.
  auto const share = sample_rows / std::max<std::size_t>(1, world);
  auto const most_copies =
    sample_bytes == 0 ? max_size : std::max<std::size_t>(1, target_bytes / sample_bytes);
  auto const most_parts =
    std::max(memory::saturating_add(most_copies, 1), memory::saturating_mul(most_copies, share));
  auto const parts =
    std::min(max_parts, std::max({std::size_t{1}, needed, std::min(wanted, most_parts)}));

  // For the reservation: an exchange cut can shorten this worker's part by less than one row,
  // so evenly spaced picks can lie in one row this often.
  auto const width  = share > 1 ? share - 1 : 1;
  auto const copies = parts <= 1 ? std::size_t{0} : std::min(parts - 1, ceil_div(parts, width));
  return {parts, copies};
}

}  // namespace sirius::op
