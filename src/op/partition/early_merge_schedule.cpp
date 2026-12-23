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

#include "op/partition/early_merge_schedule.hpp"

#include <algorithm>

namespace sirius::op {

namespace {

/// Merging stops when fewer than one row in this many repeated a key.
constexpr std::uint64_t min_repeat_share = 64;

}  // namespace

early_merge_schedule::early_merge_schedule(std::size_t num_partitions, std::uint64_t held_bytes)
  : _budget(held_bytes),
    // A quarter of a partition's share of the budget.
    _min_merge_bytes(
      std::max<std::uint64_t>(1, held_bytes / 4 / std::max<std::size_t>(1, num_partitions))),
    _partitions(num_partitions)
{
}

void early_merge_schedule::on_arrival(std::size_t partition,
                                      std::uint64_t rows,
                                      std::uint64_t bytes)
{
  std::lock_guard const guard(_mutex);
  auto& p = _partitions.at(partition);
  p.pending_rows += rows;
  p.pending_bytes += bytes;
  _held_bytes += bytes;
}

std::optional<std::size_t> early_merge_schedule::claim()
{
  std::lock_guard const guard(_mutex);
  if (_stopped || _held_bytes < _budget) { return std::nullopt; }
  std::optional<std::size_t> most;
  for (std::size_t i = 0; i < _partitions.size(); ++i) {
    auto const& p = _partitions[i];
    if (p.in_flight || p.pending_bytes < _min_merge_bytes || p.pending_rows < p.needed_rows) {
      continue;
    }
    if (!most || p.pending_bytes > _partitions[*most].pending_bytes) { most = i; }
  }
  if (most) {
    auto& p         = _partitions[*most];
    p.in_flight     = true;
    p.pending_rows  = 0;
    p.pending_bytes = 0;
  }
  return most;
}

void early_merge_schedule::on_taken(std::uint64_t bytes)
{
  std::lock_guard const guard(_mutex);
  // An arrival is counted after its batch can be taken.
  _held_bytes -= std::min(_held_bytes, bytes);
}

void early_merge_schedule::on_merged(std::size_t partition,
                                     std::uint64_t rows_in,
                                     std::uint64_t rows_out,
                                     std::uint64_t bytes_out)
{
  std::lock_guard const guard(_mutex);
  _held_bytes += bytes_out;
  ++_merged.merges;
  _merged.rows_in += rows_in;
  _merged.rows_out += rows_out;
  auto& p     = _partitions.at(partition);
  p.in_flight = false;
  // Of n rows drawn evenly from g groups, about n^2 / 2g repeat an earlier row's group while n is
  // well below g. A larger share of repeats makes this g too small, and then rows_out decides.
  auto const repeats = rows_in > rows_out ? rows_in - rows_out : 0;
  if (repeats < rows_in / min_repeat_share || repeats == 0) {
    _stopped = true;
    return;
  }
  auto const n      = static_cast<double>(rows_in);
  auto const groups = n * n / (2.0 * static_cast<double>(repeats));
  auto const until_repeats =
    groups > n ? static_cast<std::uint64_t>(groups) - rows_in : std::uint64_t{0};
  p.needed_rows = std::max(rows_out, until_repeats);
}

void early_merge_schedule::release(std::size_t partition)
{
  std::lock_guard const guard(_mutex);
  _partitions.at(partition).in_flight = false;
}

early_merge_schedule::totals early_merge_schedule::merged() const
{
  std::lock_guard const guard(_mutex);
  return _merged;
}

}  // namespace sirius::op
