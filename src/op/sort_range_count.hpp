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

#include <cudf/types.hpp>

#include <algorithm>
#include <cstddef>
#include <limits>

namespace sirius::op {

inline constexpr std::size_t max_sort_rows_per_range =
  static_cast<std::size_t>(std::numeric_limits<cudf::size_type>::max()) / 2;

namespace detail {

[[nodiscard]] constexpr std::size_t sort_range_ceil_div(std::size_t count,
                                                        std::size_t divisor) noexcept
{
  return count == 0 ? std::size_t{0} : 1 + (count - 1) / divisor;
}

//! @p count ranges, raised so that no range is expected to hold more than
//! max_sort_rows_per_range rows, and then lowered to the rows the sample has: a boundary is a
//! sampled row.
[[nodiscard]] constexpr std::size_t bound_sort_range_count(std::size_t count,
                                                           std::size_t total_rows,
                                                           std::size_t sample_rows) noexcept
{
  auto const by_rows = sort_range_ceil_div(total_rows, max_sort_rows_per_range);
  return std::min(std::max<std::size_t>(1, std::max(count, by_rows)),
                  std::max<std::size_t>(1, sample_rows));
}

}  // namespace detail

//! The number of ranges for @p total_bytes of input cut into ranges of @p target_bytes.
inline std::size_t choose_sort_range_count(std::size_t total_bytes,
                                           std::size_t total_rows,
                                           std::size_t target_bytes,
                                           std::size_t sample_rows)
{
  auto const by_bytes =
    target_bytes == 0 ? std::size_t{1} : detail::sort_range_ceil_div(total_bytes, target_bytes);
  return detail::bound_sort_range_count(by_bytes, total_rows, sample_rows);
}

/**
 * @brief What the number of sort ranges is derived from besides the data size.
 *
 * Set by the planner. The defaults describe an operator built without one: a target of a
 * fraction of the GPU memory free when the boundaries are chosen.
 */
struct sort_range_policy {
  //! Derive the target from the GPU's memory limit and the merge route (SET
  //! sort_partition_auto_sizing). false: a fraction of the GPU memory free at that moment.
  bool auto_sizing = false;
  //! Merge tasks one GPU runs at once: the executor threads per GPU (0 = unknown).
  std::size_t merge_concurrency = 0;
  //! GPUs the query runs on.
  std::size_t num_gpus = 1;
  //! Workers of a distributed sort, 1 in one process. A planner estimate of the sort's input
  //! covers them all.
  std::size_t num_workers = 1;
  //! Every range takes the one-shot merge (sort_merge_mode = 'one_shot'), which holds a whole
  //! range, its merge temporaries and its output on one GPU.
  bool one_shot_only = false;
  //! Every range takes the windowed merge (sort_merge_mode = 'windowed').
  bool windowed_only = false;
  //! In 'auto' mode, the largest range (bytes) that takes the one-shot merge; larger ones are
  //! merged in windows (0 = unknown). Set when neither flag above is.
  std::size_t auto_one_shot_range_bytes = 0;

  friend bool operator==(const sort_range_policy&, const sort_range_policy&) = default;
};

//! Inputs of choose_sort_ranges().
struct sort_range_inputs {
  std::size_t total_bytes         = 0;  ///< estimated bytes of the whole sort input
  std::size_t total_rows          = 0;  ///< estimated rows of the whole sort input (0 = unknown)
  std::size_t sample_rows         = 0;  ///< rows the boundaries are picked from
  std::size_t avg_batch_bytes     = 0;  ///< average bytes of one sorted input batch (0 = unknown)
  std::size_t gpu_limit_bytes     = 0;  ///< memory limit of one GPU
  std::size_t gpu_available_bytes = 0;  ///< GPU memory free right now
  std::size_t max_range_bytes     = 0;  ///< max_sort_partition_bytes (0 = derive)
  double memory_fraction          = 0;  ///< max_sort_partition_memory_fraction
  //! Workers whose input total_bytes covers: every worker of a distributed sort for a planner
  //! estimate, 1 for what this worker measured or projected from its own run.
  std::size_t estimate_workers = 1;
  sort_range_policy policy;
};

//! Result of choose_sort_ranges().
struct sort_range_choice {
  std::size_t num_ranges         = 1;
  std::size_t target_range_bytes = 0;         ///< the byte bound applied (0 = none)
  const char* rule               = "single";  ///< the term that decided the count, for the log
};

//! Share of a GPU's memory limit per range when the sort does not fit the GPUs (the data and its
//! sorted copy exceed their limits, so runs are spilled while the sort is still producing them).
//! Smaller ranges then keep more of each merge on the GPU: with the limit at half the data, a
//! tenth of the limit per range merged faster than a third or a fifth.
inline constexpr double sort_range_spill_fraction = 0.10;

//! How far above the one-shot threshold of 'auto' mode ranges are kept when they are meant to be
//! merged in windows: ranges are not equal in size and the data size is an estimate, so ranges
//! sized just above the threshold would partly fall under it.
inline constexpr double sort_range_windowed_route_margin = 1.2;

//! Smallest range the concurrency term creates: it never cuts the data into ranges smaller than
//! this just to give every merge thread one.
inline constexpr std::size_t sort_range_min_concurrency_bytes = std::size_t{2} << 30;

//! Smallest piece (input batch bytes / ranges) the concurrency term accepts: below it every batch
//! is cut into pieces whose per-piece handling costs more than the merge gains.
inline constexpr std::size_t sort_range_min_piece_bytes = std::size_t{4} << 20;

//! Most ranges the concurrency term asks for: more than one per executor thread of a GPU (4 by
//! default) did not merge faster on 2 or 4 GPUs.
inline constexpr std::size_t sort_range_max_concurrency = 4;

//! One-shot merges the automatic sizing leaves room for on one GPU at the same time.
inline constexpr std::size_t sort_range_one_shot_concurrent_merges = 2;

/**
 * @brief Number of ranges for a sort of the given size.
 *
 * `max_range_bytes`, when set, is the target. Otherwise, with `policy.auto_sizing` off, the
 * target is `memory_fraction` of the GPU memory free right now. Both go through
 * choose_sort_range_count().
 *
 * With auto sizing the count is the largest of
 *  - memory: ceil(data / (`memory_fraction` x GPU memory limit)) while this worker's data and
 *    its sorted copy fit the GPUs (2 x data / `estimate_workers` <= limit x `policy.num_gpus`);
 *    beyond that, ceil(data / (sort_range_spill_fraction x limit)). Both use the limit, not the
 *    free memory of one moment, so the count does not change from run to run;
 *  - one-shot (`policy.one_shot_only`): a one-shot merge needs 3 x range bytes + 8 bytes per row
 *    on the GPU, so ranges are at most limit / ((3 + 8 / row width) x 2 concurrent merges);
 *  - concurrency (`policy.windowed_only` on more than one GPU): one range per merge task a GPU
 *    runs at once (min(`policy.merge_concurrency`, sort_range_max_concurrency)), but no range
 *    smaller than sort_range_min_concurrency_bytes and no piece of an input batch smaller than
 *    sort_range_min_piece_bytes. On one GPU more ranges than the memory term gives do not merge
 *    faster.
 *
 * In 'auto' mode the count is then lowered, if needed, so that the ranges do not all fall under
 * the one-shot threshold when their one-shot merges cannot run at once: several ranges at or
 * below `policy.auto_one_shot_range_bytes` are only kept when min(ranges,
 * `policy.merge_concurrency`) one-shot merges fit the GPU limit together; otherwise the count
 * becomes the largest one whose ranges are at least sort_range_windowed_route_margin times the
 * threshold, and so are merged in windows. The target is then the size of those ranges.
 *
 * Whatever the rule, the count is bounded like choose_sort_range_count() bounds it: by the rows a
 * range may hold and by the rows of the sample.
 */
[[nodiscard]] inline sort_range_choice choose_sort_ranges(const sort_range_inputs& input)
{
  using detail::sort_range_ceil_div;
  sort_range_choice choice;
  auto const bytes = input.total_bytes;

  // An explicit target, or a fraction of the memory free now.
  if (input.max_range_bytes > 0 || !input.policy.auto_sizing) {
    if (input.max_range_bytes > 0) {
      choice.target_range_bytes = input.max_range_bytes;
      choice.rule               = "max_sort_partition_bytes";
    } else {
      choice.target_range_bytes = static_cast<std::size_t>(
        static_cast<double>(input.gpu_available_bytes) * input.memory_fraction);
      choice.rule = "fraction_of_free";
    }
    choice.num_ranges = choose_sort_range_count(
      bytes, input.total_rows, choice.target_range_bytes, input.sample_rows);
    return choice;
  }

  auto const raise = [&choice](std::size_t ranges, const char* rule) {
    if (ranges > choice.num_ranges) {
      choice.num_ranges = ranges;
      choice.rule       = rule;
    }
  };

  // Memory: a fraction of the GPU's limit. Without a known limit, fall back to the free memory.
  auto const limit = input.gpu_limit_bytes > 0 ? input.gpu_limit_bytes : input.gpu_available_bytes;
  auto const gpus  = std::max<std::size_t>(input.policy.num_gpus, 1);
  choice.target_range_bytes =
    static_cast<std::size_t>(static_cast<double>(limit) * input.memory_fraction);
  const char* memory_rule = "fraction_of_limit";
  // The sort holds the data and its sorted copy. When they do not fit the GPUs, runs are spilled
  // before the merge starts, and smaller ranges keep more of each merge on the GPU. Of an
  // estimate that covers several workers, this one sorts an equal share.
  auto const own_bytes =
    sort_range_ceil_div(bytes, std::max<std::size_t>(input.estimate_workers, 1));
  if (limit > 0 && own_bytes > (limit / 2) * gpus) {
    auto const spill_bytes =
      static_cast<std::size_t>(static_cast<double>(limit) * sort_range_spill_fraction);
    if (spill_bytes > 0 && spill_bytes < choice.target_range_bytes) {
      choice.target_range_bytes = spill_bytes;
      memory_rule               = "larger_than_gpu";
    }
  }
  if (choice.target_range_bytes > 0) {
    raise(sort_range_ceil_div(bytes, choice.target_range_bytes), memory_rule);
  }

  // One-shot merges hold the range, the merge temporaries and the output on one GPU:
  // 3 x bytes + 8 bytes per row, for sort_range_one_shot_concurrent_merges merges at once.
  if (input.policy.one_shot_only && limit > 0 && input.total_rows > 0 && bytes > 0) {
    auto const row_width      = static_cast<double>(bytes) / static_cast<double>(input.total_rows);
    auto const one_shot_bytes = static_cast<std::size_t>(
      static_cast<double>(limit) /
      ((3.0 + 8.0 / row_width) * static_cast<double>(sort_range_one_shot_concurrent_merges)));
    if (one_shot_bytes > 0 && one_shot_bytes < choice.target_range_bytes) {
      choice.target_range_bytes = one_shot_bytes;
    }
    if (one_shot_bytes > 0) {
      raise(sort_range_ceil_div(bytes, one_shot_bytes), "one_shot_memory");
    }
  }

  // Concurrency: on several GPUs, one range per merge task a GPU runs at once, while ranges and
  // the pieces each input batch is cut into stay large enough for that to pay.
  if (input.policy.windowed_only && gpus > 1 && input.policy.merge_concurrency > 1) {
    auto wanted = std::min(input.policy.merge_concurrency, sort_range_max_concurrency);
    wanted      = std::min(wanted, bytes / sort_range_min_concurrency_bytes);
    if (input.avg_batch_bytes > 0) {
      wanted = std::min(wanted, input.avg_batch_bytes / sort_range_min_piece_bytes);
    }
    raise(wanted, "merge_concurrency");
  }

  // Auto mode: ranges at or below the one-shot threshold are merged whole, as many at once as
  // there are executor threads. When those merges do not fit the GPU together, keep the ranges
  // large enough to be merged in windows instead.
  auto const auto_route = !input.policy.one_shot_only && !input.policy.windowed_only &&
                          input.policy.auto_one_shot_range_bytes > 0;
  if (auto_route && choice.num_ranges > 1 &&
      bytes / choice.num_ranges <= input.policy.auto_one_shot_range_bytes) {
    auto const range_bytes = bytes / choice.num_ranges;
    auto const row_bytes =
      input.total_rows > 0 ? 8 * (input.total_rows / choice.num_ranges) : std::size_t{0};
    auto const concurrent =
      std::min(choice.num_ranges, std::max<std::size_t>(input.policy.merge_concurrency, 1));
    if (concurrent * (3 * range_bytes + row_bytes) > limit) {
      // The largest count whose ranges stay clear of the threshold.
      auto const windowed_bytes =
        static_cast<std::size_t>(static_cast<double>(input.policy.auto_one_shot_range_bytes) *
                                 sort_range_windowed_route_margin);
      choice.num_ranges = std::max<std::size_t>(bytes / windowed_bytes, 1);
      // The size of those ranges. A worker of a distributed sort takes its count from the
      // target, rounded up (size_own_sort_ranges()): from windowed_bytes itself that is one
      // range more, which can put a handful of ranges back under the threshold.
      choice.target_range_bytes =
        std::max(windowed_bytes, sort_range_ceil_div(bytes, choice.num_ranges));
      choice.rule = "windowed_route";
    }
  }

  choice.num_ranges =
    detail::bound_sort_range_count(choice.num_ranges, input.total_rows, input.sample_rows);
  return choice;
}

}  // namespace sirius::op
