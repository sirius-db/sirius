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
#include <vector>

namespace sirius::op {

//! The most ranges that what only a planner estimate promises may add to those the workers
//! counted, by its rows or by its bytes. They hold over a trillion rows, more than a worker
//! sorts, and DuckDB's estimate for a join can be the largest uint64_t. What a worker read,
//! measured or projected from its own run is not held to this.
inline constexpr std::size_t max_estimated_sort_ranges = 1024;

//! The most ranges a worker keeps when what the workers counted needs @p counted of them: an
//! estimate adds no more than max_estimated_sort_ranges. One rule for a worker's own count and
//! for the weights of its merge cuts, which are in ranges too.
inline std::size_t estimated_sort_range_limit(std::size_t counted)
{
  return memory::saturating_add(counted, max_estimated_sort_ranges);
}
inline long double estimated_sort_range_limit(long double counted)
{
  return counted + max_estimated_sort_ranges;
}

//! The equal shares, of the plan's rows that no worker has counted, that a worker still reading
//! is sized for. An equal share cannot bound what one worker holds or receives, and sizing every
//! worker for all of those rows gives each the ranges of the whole sort. A range is sized for
//! half of cuDF's row limit (max_sort_rows_per_range), so a worker sized for two shares takes
//! four before one of its ranges passes that limit.
inline constexpr std::uint64_t uncounted_rows_margin = 2;

//! Of @p uncounted rows, which only the @p reading workers that had not read all of their input
//! can still read, what one of those workers is sized for: its equal share, rounded up, times
//! uncounted_rows_margin, and no more than all of them.
inline std::uint64_t uncounted_rows_share(std::uint64_t uncounted, std::size_t reading)
{
  auto const workers = std::max<std::uint64_t>(1, reading);
  auto const share   = uncounted / workers + (uncounted % workers == 0 ? 0 : 1);
  return share > uncounted / uncounted_rows_margin ? uncounted : share * uncounted_rows_margin;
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
  //! An equal share of every worker's input, the plan's rows counted in: what the range
  //! exchange sends each worker when all of them hold the same keys.
  exchange::input_size mean{};
  //! Additional bytes contributed to the cluster byte estimate by each sender, in worker
  //! order. These include the plan's row floor at the sender's observed width.
  std::vector<__uint128_t> unread_bytes_by_sender;
  //! The rows the workers' own estimates expect beyond those the workers counted. Only the
  //! workers that had not read all of their input can still read them.
  std::uint64_t unread_rows = 0;
  //! The planner's rows of those workers, added up. Each takes the unread rows in proportion
  //! to its own.
  __uint128_t planned_rows = 0;
  //! The rows of all workers as their own estimates give them: those counted, or the mean of
  //! the estimates if that is more. The plan's rows are not among them.
  __uint128_t expected_rows = 0;
  //! The rows the workers counted: read, measured, or projected from their own runs.
  __uint128_t counted_rows = 0;
  //! The bytes of those rows.
  __uint128_t counted_bytes = 0;
  //! Rows of the largest cluster plan left after subtracting only rows actually read.
  std::uint64_t unobserved_plan_rows = 0;
  //! The workers that had not read all of their input. Only they can still read those rows.
  std::size_t reading = 0;
  //! The most rows any estimate gives for all workers: a worker's own, or the plan's.
  __uint128_t most_rows = 0;
};

//! Of the rows the workers' estimates expect beyond those counted, the rows of the worker that
//! sent @p own, rounded up.
inline std::uint64_t unread_sort_rows(exchange::input_estimate const& own,
                                      sort_input_shares const& shares)
{
  if (shares.planned_rows == 0 || own.planner.rows == 0) { return 0; }
  // Two 64-bit factors, and no more than unread_rows: own's rows are part of the sum.
  auto const product = static_cast<__uint128_t>(shares.unread_rows) * own.planner.rows;
  return static_cast<std::uint64_t>(product / shares.planned_rows +
                                    (product % shares.planned_rows == 0 ? 0 : 1));
}

//! Of @p unread_rows rows shared among senders whose planner rows add up to @p planned_rows,
//! the bytes of the sender of @p estimate at its row width, rounded down. For the bytes of all
//! workers together: rounded up for every sender, they would add up to more than there are.
inline __uint128_t unread_sort_bytes(exchange::input_estimate const& estimate,
                                     std::uint64_t unread_rows,
                                     __uint128_t planned_rows)
{
  auto const& observed = estimate.local.rows > 0 ? estimate.local : estimate.planner;
  if (planned_rows == 0 || estimate.planner.rows == 0 || observed.rows == 0 ||
      observed.bytes == 0) {
    return 0;
  }
  constexpr auto limit = ~__uint128_t{0};
  // unread_rows * planner.rows / planned_rows rows, of observed.bytes / observed.rows bytes each.
  // The first product is of two 64-bit factors. The others are checked.
  auto const rows = static_cast<__uint128_t>(unread_rows) * estimate.planner.rows;
  // A divisor above 128 bits leaves less than a byte.
  if (planned_rows > limit / observed.rows) { return 0; }
  auto const per = planned_rows * observed.rows;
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
 * the ratio each worker measured below the sort, such as a filter's. Two totals are kept.
 *
 * What the estimates themselves expect is their mean (expected_rows). The rows of it beyond
 * those the workers counted (unread_rows) are shared among the workers still reading in
 * proportion to their own estimates, and each share is taken at that worker's own row width. A
 * width is not weighed by the rows read: a sample is cut off by bytes, so a sender with narrow
 * rows has read more of them. own_sort_input() sizes a worker's own rows from these.
 *
 * What an equal share is taken of (mean) is that mean, or the plan's own rows if those are
 * more. A projection can be low on every worker but one, and sizing below the plan's rows can
 * leave a range that the GPU cannot hold. Sizing above the input only makes smaller ranges,
 * which the sample bounds. The plan's rows do not change what a worker's own estimate adds to
 * its own input.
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
  std::uint64_t most_planned  = 0;
  std::size_t planners        = 0;
  __uint128_t observed_rows   = 0;
  sort_input_shares shares;
  shares.unread_bytes_by_sender.resize(inputs.size());
  for (auto const& estimate : inputs) {
    observed_rows += estimate.observed_rows.value_or(estimate.local.rows);
    if (estimate.still_reading()) { ++shares.reading; }
    bytes += estimate.local.bytes;
    rows += estimate.local.rows;
    if (estimate.planner.rows > 0) {
      ++planners;
      shares.planned_rows += estimate.planner.rows;
      most_planned = std::max(most_planned, estimate.planner.rows);
    } else {
      rowless_bytes = std::max(rowless_bytes, estimate.planner.bytes);
    }
  }
  auto const plan = std::max(plan_rows, most_planned);
  if (shares.reading > 0 && plan > observed_rows) {
    shares.unobserved_plan_rows = static_cast<std::uint64_t>(plan - observed_rows);
  }
  shares.counted_rows  = rows;
  shares.counted_bytes = bytes;
  shares.expected_rows = rows;
  shares.most_rows     = rows;
  if (planners > 0) {
    auto const mean = (shares.planned_rows + planners - 1) / planners;
    if (mean > rows) {
      // A mean of 64-bit values, less what was counted.
      shares.unread_rows   = static_cast<std::uint64_t>(mean - rows);
      shares.expected_rows = mean;
    }
    auto const with_plan = std::max<__uint128_t>(shares.expected_rows, plan_rows);
    if (with_plan > rows) {
      // That mean or a 64-bit value, less what was counted.
      auto const unread = static_cast<std::uint64_t>(with_plan - rows);
      for (std::size_t i = 0; i < inputs.size(); ++i) {
        auto const more = unread_sort_bytes(inputs[i], unread, shares.planned_rows);
        shares.unread_bytes_by_sender[i] = more;
        bytes                            = more > limit - bytes ? limit : bytes + more;
      }
      rows = with_plan;
    }
    shares.most_rows = std::max<__uint128_t>(rows, most_planned);
  }
  bytes            = std::max<__uint128_t>(bytes, rowless_bytes);
  auto const share = [world = inputs.size()](__uint128_t sum) {
    constexpr auto most = static_cast<__uint128_t>(std::numeric_limits<std::uint64_t>::max());
    return static_cast<std::uint64_t>(std::min(sum / world + (sum % world == 0 ? 0 : 1), most));
  };
  shares.mean = {share(bytes), share(rows)};
  return shares;
}

/**
 * @brief The input the worker that sent @p own is expected to sort if the range exchange sends
 * it all of its own rows back. Its bytes are sized from this.
 *
 * A worker that had read all of its input, or that projected it from its own run, sent it.
 * Another has the rows it had read and its share of the rows the estimates expect beyond those
 * counted, at its own row width.
 *
 * Its planner estimate covers every worker. Where that is more than the rows the estimates
 * come to together, the difference counts as this worker's too. Nothing in the estimates tells
 * a worker that holds most of the rows from one whose filter passes more of them. Counting
 * them costs smaller ranges. The plan's rows do not take that difference away: they raise
 * what an equal share is taken of, not what the estimates come to.
 */
inline exchange::input_size own_sort_input(exchange::input_estimate const& own,
                                           sort_input_shares const& shares)
{
  if (own.source() != exchange::input_source::planner) { return own.local; }
  auto const beyond = own.planner.rows > shares.expected_rows
                        ? static_cast<std::uint64_t>(own.planner.rows - shares.expected_rows)
                        : std::uint64_t{0};
  auto const unread = memory::saturating_add(unread_sort_rows(own, shares), beyond);
  return {memory::saturating_add(own.local.bytes, sort_bytes_at_width(own, unread)),
          memory::saturating_add(own.local.rows, unread)};
}

/**
 * @brief Chooses how many ranges a worker of a distributed sort keeps.
 *
 * The range exchange can send a worker all of its own input back, or every worker an equal
 * share of all of it. The count covers both, for the rows and for the bytes.
 *
 * What the rows alone need is kept before all else: a range above cuDF's row limit cannot be
 * merged. Of the cluster plan's rows that no worker has counted, a worker still reading is sized
 * for uncounted_rows_share(): twice its equal share among the workers still reading. An
 * estimate of all workers cannot bound the rows of one, and sized for all of those rows every
 * worker would keep the ranges of the whole sort. A worker that holds or receives more than four
 * such shares has a range above the row limit. For its bytes, which a range may exceed, it takes
 * its expected part (own_sort_input()).
 *
 * What the workers read, measured or projected from their own runs asks for its ranges in
 * full. What only a planner estimate promises adds no more than max_estimated_sort_ranges to
 * them, by its rows and by its bytes: such an estimate can be far above anything a worker
 * holds, and each range costs memory for its boundary whether rows reach it or not.
 *
 * Beyond the rows, a worker keeps at most one range for each row of its part of the global
 * sample, as a sort without the split does, and two when its part is shorter than that: a cut
 * can lie inside a row. The sample is all that is known of the keys, and bytes far above the
 * input would otherwise cut a few sampled keys into ranges without end. Every range costs work
 * for each batch that is cut and a place in what holds the ranges.
 *
 * @param shares The input totals from all senders.
 * @param own This worker's estimate.
 * @param local_parts The ranges this worker's own sizing chose, for an input it measured or
 * projected itself. With a planner estimate its input is worked out from @p shares.
 * @param target_bytes The bytes this worker wants in one range, 0 for no limit.
 * @param sample_rows The rows of the global sample.
 * @param world The workers of the sort.
 */
inline std::size_t size_own_sort_ranges(sort_input_shares const& shares,
                                        exchange::input_estimate const& own,
                                        std::size_t local_parts,
                                        std::size_t target_bytes,
                                        std::size_t sample_rows,
                                        std::size_t world)
{
  constexpr auto max_parts = static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max());
  // With a planner estimate this worker's input is worked out from the shares. Measured or
  // projected, it is what the worker sent, and local_parts is its own count for it.
  auto const planned = own.source() == exchange::input_source::planner;

  // The ranges that hold an amount, 0 for none of it or for no limit on a range.
  auto const ranges_of = [](std::uint64_t amount, std::size_t in_one_range) {
    return amount == 0 || in_one_range == 0
             ? std::size_t{0}
             : 1 + static_cast<std::size_t>((amount - 1) / in_one_range);
  };
  auto const by_rows = [&ranges_of](std::uint64_t rows) {
    return ranges_of(rows, max_sort_rows_per_range);
  };
  auto const by_bytes = [&ranges_of, target_bytes](std::uint64_t bytes) {
    return ranges_of(bytes, target_bytes);
  };
  auto const workers  = std::max<std::size_t>(1, world);
  auto const share_of = [workers](__uint128_t sum) {
    constexpr auto most = static_cast<__uint128_t>(std::numeric_limits<std::uint64_t>::max());
    return static_cast<std::uint64_t>(std::min(sum / workers + (sum % workers == 0 ? 0 : 1), most));
  };
  // What the workers counted asks for its ranges in full, and what only an estimate promises
  // adds no more than max_estimated_sort_ranges to them.
  auto const asked = [](std::size_t counted, std::size_t estimated) {
    return std::min(std::max(counted, estimated), estimated_sort_range_limit(counted));
  };

  // The rows: this worker's own, and an equal share of all of them. Its own, while it is still
  // reading, are what its estimate expects or its part of the rows no worker has counted.
  auto const own_plan_rows =
    own.still_reading()
      ? std::max<std::uint64_t>(
          own_sort_input(own, shares).rows,
          memory::saturating_add(own.observed_rows.value_or(own.local.rows),
                                 uncounted_rows_share(shares.unobserved_plan_rows, shares.reading)))
      : own.local.rows;
  auto const needed =
    asked(std::max(by_rows(share_of(shares.counted_rows)), by_rows(own.local.rows)),
          std::max(by_rows(share_of(shares.most_rows)), by_rows(own_plan_rows)));

  // The bytes, of the same two. A worker that measured or projected its own input chose its
  // ranges for it itself. The rows are not counted here again: they would pass the sample's
  // bound below with what an estimate asks for beyond its limit.
  auto const own_counted   = planned ? by_bytes(own.local.bytes) : local_parts;
  auto const own_estimated = planned ? by_bytes(own_sort_input(own, shares).bytes) : std::size_t{0};
  auto const wanted        = asked(std::max(by_bytes(share_of(shares.counted_bytes)), own_counted),
                            std::max(by_bytes(shares.mean.bytes), own_estimated));

  // This worker's part of the global sample is its equal share of it.
  auto const most_parts = std::max<std::size_t>(2, sample_rows / workers);
  return std::min(max_parts, std::max({std::size_t{1}, needed, std::min(wanted, most_parts)}));
}

inline std::size_t size_own_sort_ranges(std::span<exchange::input_estimate const> inputs,
                                        exchange::input_estimate const& own,
                                        std::size_t local_parts,
                                        std::size_t target_bytes,
                                        std::size_t sample_rows,
                                        std::size_t world,
                                        std::uint64_t plan_rows = 0)
{
  return size_own_sort_ranges(
    share_sort_input(inputs, plan_rows), own, local_parts, target_bytes, sample_rows, world);
}

}  // namespace sirius::op
