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

#include "op/dynamic_filter/hash_join_partition_observer.hpp"

#include "op/dynamic_filter/build_input_certification.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_partition.hpp"

namespace sirius::op {

bool hash_join_partition_observer::eligible() const
{
  auto const layout = _input.layout();
  return layout && layout->mode == partition_mode::hash &&
         layout->placement->num_partitions() > 1 && !_input.partition_keys().empty() &&
         _join.dynamic_filter_plan().multi_partition_enabled();
}

void hash_join_partition_observer::on_arrival(std::string_view port_id,
                                              cucascade::data_batch& batch)
{
  if (!_join.dynamic_filter_plan().multi_partition_enabled()) { return; }
  record_build_input_arrival(_input, port_id, batch, _arrival_ledger);
}

bool hash_join_partition_observer::before_claim()
{
  std::scoped_lock guard(_mutex);
  if (_decided) { return true; }
  if (eligible()) {
    auto const decision = decide_build_input_accumulation(_input,
                                                          _arrival_ledger,
                                                          _join.dynamic_filter_session(),
                                                          "[hash_join_partition_observer] input",
                                                          "has no accumulated dynamic filter");
    if (decision == build_input_decision::PENDING) { return false; }
    if (decision == build_input_decision::ACCUMULATING) {
      _accumulating.store(true, std::memory_order_release);
    }
  }
  if (!_accumulating.load(std::memory_order_relaxed)) { _arrival_ledger.abandon(); }
  _decided = true;
  return true;
}

std::optional<uint64_t> hash_join_partition_observer::before_transform(
  std::optional<uint64_t> original_id,
  cucascade::read_only_data_batch const& batch,
  ::cuda::stream_ref stream)
{
  // Join-wide MARK build facts (any row, any NULL key) for a hash-partitioned build.
  _join.observe_partitioned_build_batch(batch);
  if (!_accumulating.load(std::memory_order_acquire)) { return std::nullopt; }
  auto& session = _join.dynamic_filter_session();
  if (!_input.port_directive().empty() || !original_id) {
    session.decline_accumulation();
    return std::nullopt;
  }
  session.contribute(*original_id, batch, stream);
  return original_id;
}

void hash_join_partition_observer::after_transform(uint64_t id,
                                                   cucascade::memory::memory_space& space,
                                                   ::cuda::stream_ref stream)
{
  _join.dynamic_filter_session().publish_if_final(id, space, stream);
}

void hash_join_partition_observer::finalize_input()
{
  if (eligible()) { _join.dynamic_filter_session().finalize_input(); }
}

}  // namespace sirius::op
