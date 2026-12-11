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

//! The most ranges that rows no worker has counted may ask for: rows that only a planner estimate
//! promises. They hold over a trillion rows, more than a worker sorts, and DuckDB's estimate
//! for a join can be the largest uint64_t. What a worker read, measured or projected from its
//! own run is not held to this.
inline constexpr std::size_t max_estimated_sort_ranges = 1024;

//! Whether the sender of @p input had not read all of its input: what it expects in all is then
//! the planner's estimate, which covers every worker.
inline bool has_planner_estimate(exchange::input_estimate const& input)
{
  return input.planner.rows > 0 || input.planner.bytes > 0;
}

//! The bytes of @p rows rows of the sender of @p estimate: at the width of the rows it had read,
//! or of its planner estimate when it had read none. Rounded up, and no more than the largest
//! uint64_t.
inline std::uint64_t sort_bytes_at_width(exchange::input_estimate const& estimate,
                                         std::uint64_t rows)
{
  auto const& observed = estimate.local.rows > 0 ? estimate.local : estimate.planner;
  if (observed.rows == 0) { return 0; }
  // Two 64-bit factors: the product cannot overflow.
  auto const product   = static_cast<__uint128_t>(rows) * observed.bytes;
  auto const scaled    = product / observed.rows + (product % observed.rows == 0 ? 0 : 1);
  constexpr auto limit = std::numeric_limits<std::uint64_t>::max();
  return scaled > limit ? limit : static_cast<std::uint64_t>(scaled);
}

//! How the input of a distributed sort is shared among its workers.
struct sort_input_shares {
  //! An equal share of every worker's input: what the range exchange sends each worker.
  exchange::input_size mean{};
  //! The rows expected beyond those the workers counted. Only the workers that had not read
  //! all of their input can still read them.
  std::uint64_t unread_rows = 0;
  //! The planner's rows of those workers, added up. Each takes the unread rows in proportion
  //! to its own.
  __uint128_t planned_rows = 0;
  //! The rows of all workers together: those counted and the unread ones.
  __uint128_t total_rows = 0;
  //! The rows the workers counted: read, measured, or projected from their own runs.
  __uint128_t counted_rows = 0;
  //! The most rows any worker's planner estimate gives for all workers.
  std::uint64_t most_planned_rows = 0;
};

//! Of the rows no worker has counted yet, those of the worker that sent @p own, rounded up.
inline std::uint64_t unread_sort_rows(exchange::input_estimate const& own,
                                      sort_input_shares const& shares)
{
  if (shares.planned_rows == 0 || own.planner.rows == 0) { return 0; }
  // Two 64-bit factors, and no more than unread_rows: own's rows are part of the sum.
  auto const product = static_cast<__uint128_t>(shares.unread_rows) * own.planner.rows;
  return static_cast<std::uint64_t>(product / shares.planned_rows +
                                    (product % shares.planned_rows == 0 ? 0 : 1));
}

//! The bytes of those rows at the sender's row width, rounded down. For the bytes of all workers
//! together: rounded up for every sender, they would add up to more than there are.
inline __uint128_t unread_sort_bytes(exchange::input_estimate const& estimate,
                                     sort_input_shares const& shares)
{
  auto const& observed = estimate.local.rows > 0 ? estimate.local : estimate.planner;
  if (shares.planned_rows == 0 || estimate.planner.rows == 0 || observed.rows == 0 ||
      observed.bytes == 0) {
    return 0;
  }
  constexpr auto limit = ~__uint128_t{0};
  // unread_rows * planner.rows / planned_rows rows, of observed.bytes / observed.rows bytes each.
  // The first product is of two 64-bit factors. The others are checked.
  auto const rows = static_cast<__uint128_t>(shares.unread_rows) * estimate.planner.rows;
  // A divisor above 128 bits leaves less than a byte.
  if (shares.planned_rows > limit / observed.rows) { return 0; }
  auto const per = shares.planned_rows * observed.rows;
  if (rows <= limit / observed.bytes) { return rows * observed.bytes / per; }
  auto const whole = rows / per;
  return whole > limit / observed.bytes ? limit : whole * observed.bytes;
}

/**
 * @brief Works out every worker's input together from the estimates the workers sent.
 *
 * A worker that had read all of its input sent what it measured. Another sent the rows it had
 * read and a planner estimate, which covers every worker and so counts once.
 *
 * The planner estimates of the workers still reading need not agree: a scan projection carries
 * the ratio each worker measured below the sort, such as a filter's. The rows of all workers
 * are taken as their mean, or as the plan's own rows if those are more. A projection can be
 * low on every worker but one, and sizing below the plan's rows can leave a range that the GPU
 * cannot hold. Sizing above the input only makes smaller ranges, which the sample bounds.
 *
 * The rows beyond those the workers counted are shared among the workers still reading in
 * proportion to their own estimates, and each share is taken at that worker's own row width. A
 * width is not weighed by the rows read: a sample is cut off by bytes, so a sender with narrow
 * rows has read more of them.
 *
 * @param inputs Every worker's estimate of its input.
 * @param plan_rows The rows the plan estimates for every worker, as the planner gave them; 0
 * for none. They count only while a worker is still reading.
 */
inline sort_input_shares share_sort_input(std::span<exchange::input_estimate const> inputs,
                                          std::uint64_t plan_rows = 0)
{
  if (inputs.empty()) { return {}; }
  constexpr auto limit = ~__uint128_t{0};
  // Each estimate fits uint64_t, but their sum can exceed it.
  __uint128_t bytes = 0;
  __uint128_t rows  = 0;
  // A planner estimate that came with no rows cannot be shared out by rows. It counts once.
  std::uint64_t rowless_bytes = 0;
  std::size_t planners        = 0;
  sort_input_shares shares;
  for (auto const& estimate : inputs) {
    bytes += estimate.local.bytes;
    rows += estimate.local.rows;
    if (estimate.planner.rows > 0) {
      ++planners;
      shares.planned_rows += estimate.planner.rows;
      shares.most_planned_rows = std::max(shares.most_planned_rows, estimate.planner.rows);
    } else {
      rowless_bytes = std::max(rowless_bytes, estimate.planner.bytes);
    }
  }
  shares.counted_rows = rows;
  if (planners > 0) {
    auto const expected =
      std::max<__uint128_t>((shares.planned_rows + planners - 1) / planners, plan_rows);
    if (expected > rows) {
      // A mean of 64-bit values or one of them, less what was counted.
      shares.unread_rows = static_cast<std::uint64_t>(expected - rows);
      rows               = expected;
      for (auto const& estimate : inputs) {
        auto const unread = unread_sort_bytes(estimate, shares);
        bytes             = unread > limit - bytes ? limit : bytes + unread;
      }
    }
  }
  bytes             = std::max<__uint128_t>(bytes, rowless_bytes);
  shares.total_rows = rows;
  auto const share  = [world = inputs.size()](__uint128_t sum) {
    constexpr auto most = static_cast<__uint128_t>(std::numeric_limits<std::uint64_t>::max());
    return static_cast<std::uint64_t>(std::min(sum / world + (sum % world == 0 ? 0 : 1), most));
  };
  shares.mean = {share(bytes), share(rows)};
  return shares;
}

inline exchange::input_size mean_sort_input(std::span<exchange::input_estimate const> inputs,
                                            std::uint64_t plan_rows = 0)
{
  return share_sort_input(inputs, plan_rows).mean;
}

/**
 * @brief The input the worker that sent @p own may have to sort.
 *
 * A worker that had read all of its input, or that projected it from its own run, sent it.
 * Another has the rows it had read and its share of the rows no worker has counted yet, at its
 * own row width.
 *
 * Its planner estimate covers every worker. Where that is more than the rows of all workers
 * come to, the difference counts as this worker's too. Nothing in the estimates tells a worker
 * that holds most of the rows from one whose filter passes more of them, and the range exchange
 * can send a worker all of its own rows back. Counting them costs smaller ranges. Leaving them
 * out can cost a range above cuDF's row limit.
 */
inline exchange::input_size own_sort_input(exchange::input_estimate const& own,
                                           sort_input_shares const& shares)
{
  if (!has_planner_estimate(own)) { return own.local; }
  auto const beyond = own.planner.rows > shares.total_rows
                        ? static_cast<std::uint64_t>(own.planner.rows - shares.total_rows)
                        : std::uint64_t{0};
  auto const unread = memory::saturating_add(unread_sort_rows(own, shares), beyond);
  return {memory::saturating_add(own.local.bytes, sort_bytes_at_width(own, unread)),
          memory::saturating_add(own.local.rows, unread)};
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

/**
 * @brief Chooses how many ranges a worker of a distributed sort keeps.
 *
 * The count is the larger of the one for the worker's own input and the one for an equal share
 * of every worker's input.
 *
 * What the rows alone need is kept before all else: a range above cuDF's row limit cannot be
 * merged. The range exchange can send a worker all of its own input back, or every worker an
 * equal share. Rows the workers read, measured or projected from their own runs count in full.
 * Rows that only a planner estimate promises count too, up to max_estimated_sort_ranges ranges:
 * such an estimate can be far above anything a worker holds, and each range costs memory for
 * its boundary whether rows reach it or not.
 *
 * Beyond that, a worker keeps at most one range for each row of its part of the global sample,
 * as a sort without the split does, and two when its part is shorter than that: a cut can lie
 * inside a row. The sample is all that is known of the keys, and an estimate far above the
 * input would otherwise cut a few sampled keys into ranges without end. Every range costs work
 * for each batch that is cut and a place in what holds the ranges.
 *
 * @param inputs Every worker's estimate of its input.
 * @param own This worker's estimate.
 * @param local_parts The ranges this worker's own sizing chose, for an input it measured or
 * projected itself. With a planner estimate its input is worked out from @p inputs.
 * @param target_bytes The bytes this worker wants in one range, 0 for no limit.
 * @param sample_rows The rows of the global sample.
 * @param world The workers of the sort.
 * @param plan_rows The rows the plan estimates for every worker, as this worker's own plan
 * gives them; 0 for none.
 */
inline std::size_t size_own_sort_ranges(std::span<exchange::input_estimate const> inputs,
                                        exchange::input_estimate const& own,
                                        std::size_t local_parts,
                                        std::size_t target_bytes,
                                        std::size_t sample_rows,
                                        std::size_t world,
                                        std::uint64_t plan_rows = 0)
{
  constexpr auto max_parts = static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max());
  auto const shares        = share_sort_input(inputs, plan_rows);
  auto const own_input     = own_sort_input(own, shares);
  auto const own_parts =
    has_planner_estimate(own) ? sort_range_count_for(own_input, target_bytes) : local_parts;
  auto const wanted = received_sort_range_count(shares.mean, target_bytes, own_parts);

  auto const by_rows = [](std::uint64_t rows) {
    return rows == 0 ? std::size_t{0}
                     : 1 + static_cast<std::size_t>((rows - 1) / max_sort_rows_per_range);
  };
  auto const workers  = std::max<std::size_t>(1, world);
  auto const share_of = [workers](__uint128_t rows) {
    constexpr auto most = static_cast<__uint128_t>(std::numeric_limits<std::uint64_t>::max());
    return static_cast<std::uint64_t>(
      std::min(rows / workers + (rows % workers == 0 ? 0 : 1), most));
  };
  // The rows the workers counted: this worker's own, and an equal share of all of them.
  auto const counted = std::max(by_rows(share_of(shares.counted_rows)), by_rows(own.local.rows));
  // The rows the estimates promise beyond those. The mean of the workers' estimates can fall
  // below one of them that is right, so an equal share is taken of the most that any gives.
  auto const most_rows = std::max<__uint128_t>(shares.total_rows, shares.most_planned_rows);
  auto const estimated = std::max(by_rows(share_of(most_rows)), by_rows(own_input.rows));
  auto const needed    = std::max(counted, std::min(estimated, max_estimated_sort_ranges));

  // This worker's part of the global sample is its equal share of it.
  auto const most_parts = std::max<std::size_t>(2, sample_rows / workers);
  return std::min(max_parts, std::max({std::size_t{1}, needed, std::min(wanted, most_parts)}));
}

}  // namespace sirius::op
