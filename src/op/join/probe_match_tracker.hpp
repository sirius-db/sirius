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

#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace sirius::op::join {

/// One bit per row of a probe batch, in the word layout of a cuDF bitmask.
using match_word = std::uint32_t;

/// The rows of a probe batch that some build batch matched.
struct matched_rows {
  /// Rows of the probe batch.
  std::size_t rows = 0;
  /// Bit `i` is set when row `i` matched; bits at and after `rows` are zero.
  std::vector<match_word> bits;

  /// Rows whose bit is not set.
  [[nodiscard]] std::size_t unmatched_count() const;

  /// One bit per row, set when the row did not match; bits at and after `rows` are zero.
  [[nodiscard]] std::vector<match_word> unmatched_bits() const;
};

/// Bits of one `match_word`.
inline constexpr std::size_t match_word_bits = 8 * sizeof(match_word);

/// Words that hold one bit for each of @p rows rows.
[[nodiscard]] constexpr std::size_t match_words(std::size_t rows) noexcept
{
  return (rows + match_word_bits - 1) / match_word_bits;
}

/**
 * @brief Which probe rows of a hash join matched, kept across the tasks of one probe batch
 *
 * A LEFT or ANTI hash join whose build side stays in several batches joins a probe batch with one
 * build batch per task. Such a task knows only which probe rows match its own build batch, while
 * the join pads, or keeps, a probe row only when no build batch matches it. This tracker holds
 * what the tasks of a probe batch found, and says when the last of them has completed, so that one
 * more task can then return the batch's unmatched rows.
 *
 * It counts tasks that completed, not tasks that were issued: the tasks of a probe batch run
 * concurrently. A completion is counted once per build batch and merging is an OR, so a pair
 * that reports twice changes nothing.
 *
 * Thread-safe. It takes no other lock, so it can be called while a batch lock is held.
 */
class probe_match_tracker {
 public:
  /// A probe batch whose pair tasks have all completed.
  struct ready_batch {
    std::uint64_t probe_batch_id = 0;
    std::size_t partition        = 0;
  };

  /**
   * @brief Counts one pair task issued for a probe batch
   *
   * The first call for a batch starts its record.
   *
   * @param probe_batch_id The probe batch of the pair
   * @param partition The partition of the batch
   * @param build_batches Build batches of the partition, each of which the batch is paired with
   * @throws std::logic_error if the batch was started with another partition or count, if more
   *         pairs are issued than build batches exist, or if @p build_batches is zero
   */
  void note_pair_issued(std::uint64_t probe_batch_id,
                        std::size_t partition,
                        std::size_t build_batches);

  /**
   * @brief Merges the matches of a pair task that completed
   *
   * @param probe_batch_id The probe batch of the pair
   * @param build_batch_id The build batch of the pair
   * @param rows Rows of the probe batch
   * @param matched One bit per row, set where the row matched the task's build batch
   * @return Whether this call completed the last pair task of the batch. A repeated completion
   *         of the same pair returns false
   * @throws std::logic_error if the batch has no record, if more pairs complete than were
   *         issued, or if @p rows or the size of @p matched disagrees with an earlier task
   */
  bool complete_pair(std::uint64_t probe_batch_id,
                     std::uint64_t build_batch_id,
                     std::size_t rows,
                     std::span<match_word const> matched);

  /// Whether a batch is waiting to be claimed.
  [[nodiscard]] bool has_ready() const;

  /// Claims the batch that became ready first, or nullopt when none is waiting. Each batch is
  /// claimed once.
  [[nodiscard]] std::optional<ready_batch> claim_ready();

  /**
   * @brief The matched rows of a claimed batch
   *
   * @throws std::logic_error if the batch has not been claimed
   */
  [[nodiscard]] matched_rows matched(std::uint64_t probe_batch_id) const;

  /// Drops the record of a claimed batch. Unknown batches are ignored, so a repeated call is
  /// harmless.
  void finish(std::uint64_t probe_batch_id);

  /// Batches with a record: started and not yet finished.
  [[nodiscard]] std::size_t pending() const;

 private:
  struct record {
    std::size_t partition     = 0;
    std::size_t build_batches = 0;
    std::size_t pairs_issued  = 0;
    /// Build batches whose pair has completed.
    std::vector<std::uint64_t> completed;
    bool claimed = false;
    std::optional<std::size_t> rows;
    std::vector<match_word> bits;
  };

  mutable std::mutex _mutex;
  std::unordered_map<std::uint64_t, record> _records;
  /// Batches whose pairs have all completed, oldest first, not yet claimed.
  std::deque<std::uint64_t> _ready;
};

}  // namespace sirius::op::join
