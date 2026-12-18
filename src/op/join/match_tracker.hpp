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

#include "op/join/match_bits.hpp"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sirius::op::join {

/// The side of a hash join a batch arrives on.
enum class join_side : std::uint8_t { probe, build };

/**
 * @brief Which rows of a hash join's batches matched, kept across the tasks of each batch
 *
 * An outer join preserves a side: it outputs every row of that side, matched or not. When both
 * sides stay in several batches, a task joins one batch of each side and knows only the matches
 * of its own pair, while a row is unmatched only when no batch of the other side matches it. So
 * the join records the matches of each batch of a preserved side (the probe side for LEFT and
 * ANTI, the build side for RIGHT and RIGHT ANTI, both for FULL OUTER), and one more task per
 * recorded batch then outputs its unmatched rows.
 *
 * This tracker holds the record of each such batch and says when the batch is finished: the
 * other side of its partition is complete, and a pair with every batch of that side has
 * completed. The matches themselves are bits on the GPU (match_bits), which the pair tasks set.
 *
 * It counts pairs that completed, not pairs that were issued: the pairs of a batch run at the
 * same time. A completion is counted once per batch of the other side, and setting a bit twice
 * changes nothing, so a pair that runs twice is harmless.
 *
 * A join that keeps its build side's table across probe tasks (a kept build) records that one
 * build batch. Its pairs are its probe tasks, which arrive one by one, so their number is not
 * known from the other side's batches: close_issued() declares it once no more can come.
 *
 * A batch is named by its side and its id. An id is unique within a side only: a join of an input
 * with itself can receive the same batch on both sides, and records it once for each.
 *
 * Thread-safe. It takes no other lock, so it can be called while a batch lock is held.
 */
class match_tracker {
 public:
  /// A recorded batch whose pairs have all completed.
  struct ready_batch {
    std::uint64_t batch_id = 0;
    std::size_t partition  = 0;
    join_side side         = join_side::probe;
  };

  /**
   * @brief Counts one pair task issued for a recorded batch
   *
   * The first call for a batch, here or in close(), starts its record.
   *
   * @param side The side the batch is on
   * @param batch_id The recorded batch of the pair
   * @param partition The partition of the batch
   * @throws std::logic_error if the batch was started with another partition, or if more pairs are
   *         issued than close() declared
   */
  void note_pair_issued(join_side side, std::uint64_t batch_id, std::size_t partition);

  /**
   * @brief Declares how many pairs a recorded batch has in all
   *
   * Called once the other side of the batch's partition is complete, so that the number of its
   * batches is final. Repeating the call with the same number changes nothing.
   *
   * @param side The side the batch is on
   * @param batch_id The recorded batch
   * @param partition The partition of the batch
   * @param pairs Batches of the other side in the partition, each of which the batch is paired
   *        with
   * @return Whether this call made the batch ready: every one of its pairs had completed
   * @throws std::logic_error if @p pairs is zero, differs from an earlier call, or is less than
   *         the pairs already issued, or if the batch was started with another partition
   */
  bool close(join_side side, std::uint64_t batch_id, std::size_t partition, std::size_t pairs);

  /**
   * @brief Declares that the pairs issued so far are all the pairs of a recorded batch
   *
   * For a batch whose pairs are not counted from the other side's batches. Called once no further
   * pair can be issued; a batch with no pair at all is ready at once. Repeating the call changes
   * nothing.
   *
   * @param side The side the batch is on
   * @param batch_id The recorded batch
   * @param partition The partition of the batch
   * @return Whether this call made the batch ready
   * @throws std::logic_error if the batch was started with another partition
   */
  bool close_issued(join_side side, std::uint64_t batch_id, std::size_t partition);

  /**
   * @brief Counts a pair task of a recorded batch that completed
   *
   * The task has set its matches in the batch's bits and synchronized its stream.
   *
   * @param side The side the recorded batch is on
   * @param batch_id The recorded batch of the pair
   * @param other_batch_id The batch of the other side
   * @return Whether this call made the batch ready. A repeated completion of the same pair
   *         returns false
   * @throws std::logic_error if the batch has no record, or if more pairs complete than were
   *         issued
   */
  bool complete_pair(join_side side, std::uint64_t batch_id, std::uint64_t other_batch_id);

  /**
   * @brief The bits of a recorded batch
   *
   * @throws std::logic_error if the batch has no record
   */
  [[nodiscard]] std::shared_ptr<match_bits> bits(join_side side, std::uint64_t batch_id) const;

  /// Whether a batch is waiting to be claimed.
  [[nodiscard]] bool has_ready() const;

  /// Claims the batch that became ready first, or nullopt when none is waiting. Each batch is
  /// claimed once.
  [[nodiscard]] std::optional<ready_batch> claim_ready();

  /// Drops the record of a batch. Unknown batches are ignored, so a repeated call is harmless.
  void finish(join_side side, std::uint64_t batch_id);

  /// Drops every record and returns their bits, for a join that stops before the last step of
  /// every batch (a LIMIT above it was met) and frees what it still holds.
  [[nodiscard]] std::vector<std::shared_ptr<match_bits>> release_all();

  /// Batches with a record: started and not yet finished.
  [[nodiscard]] std::size_t pending() const;

  /// Batches with a record that no claim_ready() has returned yet: their last step is still to be
  /// issued.
  [[nodiscard]] std::size_t unclaimed() const;

 private:
  /// A recorded batch: its side, then its id.
  using key = std::pair<join_side, std::uint64_t>;

  struct record {
    std::size_t partition = 0;
    std::size_t issued    = 0;
    /// Batches of the other side whose pair has completed.
    std::unordered_set<std::uint64_t> completed;
    /// Pairs in all, once close() has declared them.
    std::optional<std::size_t> pairs;
    /// Whether the batch has been put in `_ready`.
    bool queued = false;
    /// Whether claim_ready() has returned the batch.
    bool claimed = false;
    std::shared_ptr<match_bits> bits;
  };

  /// The record of a batch, started if it has none. Must be called with `_mutex` held.
  record& record_of(key const& batch, std::size_t partition);

  /// Queues a batch once every one of its pairs has completed. Must be called with `_mutex` held.
  bool queue_if_ready(key const& batch, record& rec);

  mutable std::mutex _mutex;
  std::map<key, record> _records;
  /// Batches whose pairs have all completed, oldest first, not yet claimed.
  std::deque<key> _ready;
};

}  // namespace sirius::op::join
