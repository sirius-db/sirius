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

#include "op/join/probe_match_tracker.hpp"

#include <cudf/types.hpp>

#include <algorithm>
#include <bit>
#include <functional>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace sirius::op::join {

// The bits travel to and from the GPU as a cuDF bitmask.
static_assert(std::is_same_v<match_word, cudf::bitmask_type>);

namespace {

/// The valid bits of the last word of @p rows rows; all bits when the last word is full.
[[nodiscard]] constexpr match_word tail_mask(std::size_t rows) noexcept
{
  auto const used = rows % match_word_bits;
  return used == 0 ? ~match_word{0} : (match_word{1} << used) - 1;
}

[[noreturn]] void fail(std::uint64_t probe_batch_id, char const* what)
{
  throw std::logic_error("probe_match_tracker: probe batch " + std::to_string(probe_batch_id) +
                         " " + what);
}

}  // namespace

std::size_t matched_rows::unmatched_count() const
{
  std::size_t matched = 0;
  for (auto const word : bits) {
    matched += static_cast<std::size_t>(std::popcount(word));
  }
  return rows - matched;
}

std::vector<match_word> matched_rows::unmatched_bits() const
{
  std::vector<match_word> out(bits.size());
  std::ranges::transform(bits, out.begin(), [](match_word word) { return ~word; });
  if (!out.empty()) { out.back() &= tail_mask(rows); }
  return out;
}

void probe_match_tracker::note_pair_issued(std::uint64_t probe_batch_id,
                                           std::size_t partition,
                                           std::size_t build_batches)
{
  if (build_batches == 0) { fail(probe_batch_id, "has no build batch to pair with"); }
  std::lock_guard<std::mutex> lg(_mutex);
  auto [it, started] = _records.try_emplace(probe_batch_id);
  auto& rec          = it->second;
  if (started) {
    rec.partition     = partition;
    rec.build_batches = build_batches;
  } else if (rec.partition != partition || rec.build_batches != build_batches) {
    fail(probe_batch_id, "changed its partition or its number of build batches");
  }
  if (rec.pairs_issued == rec.build_batches) {
    fail(probe_batch_id, "was issued more pairs than it has build batches");
  }
  ++rec.pairs_issued;
}

bool probe_match_tracker::complete_pair(std::uint64_t probe_batch_id,
                                        std::uint64_t build_batch_id,
                                        std::size_t rows,
                                        std::span<match_word const> matched)
{
  if (matched.size() != match_words(rows)) {
    fail(probe_batch_id, "reported matched bits of the wrong size");
  }
  std::lock_guard<std::mutex> lg(_mutex);
  auto const it = _records.find(probe_batch_id);
  if (it == _records.end()) { fail(probe_batch_id, "completed a pair without a record"); }
  auto& rec           = it->second;
  bool const repeated = std::ranges::find(rec.completed, build_batch_id) != rec.completed.end();
  if (!repeated && rec.completed.size() == rec.pairs_issued) {
    fail(probe_batch_id, "completed more pairs than were issued");
  }
  if (!rec.rows) {
    rec.rows = rows;
    rec.bits.assign(matched.begin(), matched.end());
  } else {
    if (*rec.rows != rows) { fail(probe_batch_id, "changed its row count between pairs"); }
    std::ranges::transform(rec.bits, matched, rec.bits.begin(), std::bit_or{});
  }
  if (!rec.bits.empty()) { rec.bits.back() &= tail_mask(rows); }
  if (repeated) { return false; }
  rec.completed.push_back(build_batch_id);
  bool const ready = rec.completed.size() == rec.build_batches;
  if (ready) { _ready.push_back(probe_batch_id); }
  return ready;
}

bool probe_match_tracker::has_ready() const
{
  std::lock_guard<std::mutex> lg(_mutex);
  return !_ready.empty();
}

std::optional<probe_match_tracker::ready_batch> probe_match_tracker::claim_ready()
{
  std::lock_guard<std::mutex> lg(_mutex);
  if (_ready.empty()) { return std::nullopt; }
  auto const probe_batch_id = _ready.front();
  _ready.pop_front();
  auto& rec   = _records.at(probe_batch_id);
  rec.claimed = true;
  return ready_batch{probe_batch_id, rec.partition};
}

matched_rows probe_match_tracker::matched(std::uint64_t probe_batch_id) const
{
  std::lock_guard<std::mutex> lg(_mutex);
  auto const it = _records.find(probe_batch_id);
  if (it == _records.end() || !it->second.claimed) {
    fail(probe_batch_id, "was read before it was claimed");
  }
  return matched_rows{it->second.rows.value_or(0), it->second.bits};
}

void probe_match_tracker::finish(std::uint64_t probe_batch_id)
{
  std::lock_guard<std::mutex> lg(_mutex);
  _records.erase(probe_batch_id);
}

std::size_t probe_match_tracker::pending() const
{
  std::lock_guard<std::mutex> lg(_mutex);
  return _records.size();
}

}  // namespace sirius::op::join
