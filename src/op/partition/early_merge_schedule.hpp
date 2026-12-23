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
#include <mutex>
#include <optional>
#include <vector>

namespace sirius::op {

/// When a grouped aggregate's PARTITION merges partials before all of them have arrived.
struct early_merge_limits {
  /// What the GPUs and the host hold before they spill. 0 never merges early.
  std::uint64_t memory_bytes = 0;
  /// The most bytes one merge takes.
  std::uint64_t merge_bytes = 0;

  /// The input at which PARTITION starts before its input is complete. Well below the memory: with
  /// memory full, partitioning what waits is slow and goes to the disk.
  [[nodiscard]] std::uint64_t start_bytes() const { return memory_bytes / 4; }
  /// The partials that may wait in the partitions without a merge.
  [[nodiscard]] std::uint64_t held_bytes() const { return memory_bytes / 2; }
};

/**
 * @brief Decides when a PARTITION merges the grouped partials it has written to one partition.
 *
 * Rows that fit in memory are cheaper to merge once, at the end, so nothing is merged while the
 * partials hold less than a budget. Above it, the partition with the most new bytes comes first.
 *
 * A merge pays off only once a partition's rows repeat keys. Each merge shows how often they do,
 * which gives a rough count of the partition's groups. The next merge waits until as many rows have
 * arrived as the last one left, and until its rows would reach that count. The partitions are
 * alike, because rows reach them by hash: once one of them repeats almost no key, merging stops for
 * all.
 *
 * At most one merge per partition is in flight. All members are safe to call concurrently.
 */
class early_merge_schedule {
 public:
  /// @param num_partitions Partitions the rows are routed to
  /// @param held_bytes The partials of all partitions that may wait without a merge
  early_merge_schedule(std::size_t num_partitions, std::uint64_t held_bytes);

  /// Record a batch of @p rows partials, not merged yet, for @p partition.
  void on_arrival(std::size_t partition, std::uint64_t rows, std::uint64_t bytes);

  /// A partition whose rows are worth merging now, or nullopt. The caller owns that merge until it
  /// calls on_merged() or release(), and reports what it took with on_taken().
  [[nodiscard]] std::optional<std::size_t> claim();

  /// The claimed merge took @p bytes out of its partition.
  void on_taken(std::uint64_t bytes);

  /// The merge of @p partition took @p rows_in rows and left @p rows_out rows of @p bytes_out.
  void on_merged(std::size_t partition,
                 std::uint64_t rows_in,
                 std::uint64_t rows_out,
                 std::uint64_t bytes_out);

  /// Give up the claim of @p partition without a merge.
  void release(std::size_t partition);

  struct totals {
    std::uint64_t merges   = 0;
    std::uint64_t rows_in  = 0;
    std::uint64_t rows_out = 0;
  };
  [[nodiscard]] totals merged() const;

 private:
  struct state {
    std::uint64_t pending_rows  = 0;  ///< Arrived since the last claim
    std::uint64_t pending_bytes = 0;
    std::uint64_t needed_rows   = 0;  ///< pending_rows the next merge waits for
    bool in_flight              = false;
  };
  std::uint64_t _budget;
  std::uint64_t _min_merge_bytes;  ///< New bytes a partition needs for its next merge
  std::uint64_t _held_bytes = 0;   ///< In all partitions, without the merges in flight
  mutable std::mutex _mutex;
  std::vector<state> _partitions;
  bool _stopped = false;
  totals _merged;
};

}  // namespace sirius::op
