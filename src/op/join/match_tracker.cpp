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

#include "op/join/match_tracker.hpp"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace sirius::op::join {

namespace {

[[noreturn]] void fail(std::uint64_t batch_id, char const* what)
{
  throw std::logic_error("match_tracker: batch " + std::to_string(batch_id) + " " + what);
}

}  // namespace

match_tracker::record& match_tracker::record_of(key const& batch, std::size_t partition)
{
  auto [it, started] = _records.try_emplace(batch);
  auto& rec          = it->second;
  if (started) {
    rec.partition = partition;
    rec.bits      = std::make_shared<match_bits>();
  } else if (rec.partition != partition) {
    fail(batch.second, "changed its partition");
  }
  return rec;
}

bool match_tracker::queue_if_ready(key const& batch, record& rec)
{
  if (rec.queued || !rec.pairs || rec.completed.size() != *rec.pairs) { return false; }
  rec.queued = true;
  _ready.push_back(batch);
  return true;
}

void match_tracker::note_pair_issued(join_side side, std::uint64_t batch_id, std::size_t partition)
{
  std::lock_guard<std::mutex> lg(_mutex);
  auto& rec = record_of({side, batch_id}, partition);
  if (rec.pairs && rec.issued == *rec.pairs) {
    fail(batch_id, "was issued more pairs than the other side has batches");
  }
  ++rec.issued;
}

bool match_tracker::close(join_side side,
                          std::uint64_t batch_id,
                          std::size_t partition,
                          std::size_t pairs)
{
  if (pairs == 0) { fail(batch_id, "has no batch of the other side to pair with"); }
  std::lock_guard<std::mutex> lg(_mutex);
  key const batch{side, batch_id};
  auto& rec = record_of(batch, partition);
  if (rec.pairs && *rec.pairs != pairs) { fail(batch_id, "changed its number of pairs"); }
  if (rec.issued > pairs) { fail(batch_id, "was issued more pairs than the other side has"); }
  rec.pairs = pairs;
  return queue_if_ready(batch, rec);
}

bool match_tracker::close_issued(join_side side, std::uint64_t batch_id, std::size_t partition)
{
  std::lock_guard<std::mutex> lg(_mutex);
  key const batch{side, batch_id};
  auto& rec = record_of(batch, partition);
  if (rec.pairs && *rec.pairs != rec.issued) { fail(batch_id, "changed its number of pairs"); }
  rec.pairs = rec.issued;
  return queue_if_ready(batch, rec);
}

bool match_tracker::complete_pair(join_side side,
                                  std::uint64_t batch_id,
                                  std::uint64_t other_batch_id)
{
  std::lock_guard<std::mutex> lg(_mutex);
  auto const it = _records.find({side, batch_id});
  if (it == _records.end()) { fail(batch_id, "completed a pair without a record"); }
  auto& rec = it->second;
  if (rec.completed.contains(other_batch_id)) { return false; }
  if (rec.completed.size() == rec.issued) { fail(batch_id, "completed more pairs than issued"); }
  rec.completed.insert(other_batch_id);
  return queue_if_ready(it->first, rec);
}

std::shared_ptr<match_bits> match_tracker::bits(join_side side, std::uint64_t batch_id) const
{
  std::lock_guard<std::mutex> lg(_mutex);
  auto const it = _records.find({side, batch_id});
  if (it == _records.end()) { fail(batch_id, "has no record"); }
  return it->second.bits;
}

bool match_tracker::has_ready() const
{
  std::lock_guard<std::mutex> lg(_mutex);
  return !_ready.empty();
}

std::optional<match_tracker::ready_batch> match_tracker::claim_ready()
{
  std::lock_guard<std::mutex> lg(_mutex);
  if (_ready.empty()) { return std::nullopt; }
  auto const batch = _ready.front();
  _ready.pop_front();
  auto& rec   = _records.at(batch);
  rec.claimed = true;
  return ready_batch{batch.second, rec.partition, batch.first};
}

void match_tracker::finish(join_side side, std::uint64_t batch_id)
{
  std::lock_guard<std::mutex> lg(_mutex);
  _records.erase({side, batch_id});
}

std::vector<std::shared_ptr<match_bits>> match_tracker::release_all()
{
  std::lock_guard<std::mutex> lg(_mutex);
  std::vector<std::shared_ptr<match_bits>> released;
  released.reserve(_records.size());
  for (auto& [batch, rec] : _records) {
    released.push_back(std::move(rec.bits));
  }
  _records.clear();
  _ready.clear();
  return released;
}

std::size_t match_tracker::pending() const
{
  std::lock_guard<std::mutex> lg(_mutex);
  return _records.size();
}

std::size_t match_tracker::unclaimed() const
{
  std::lock_guard<std::mutex> lg(_mutex);
  return static_cast<std::size_t>(
    std::ranges::count_if(_records, [](auto const& entry) { return !entry.second.claimed; }));
}

}  // namespace sirius::op::join
