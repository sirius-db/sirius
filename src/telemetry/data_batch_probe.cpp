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

#include "telemetry/data_batch_probe.hpp"

#include "telemetry/data_batch_events.hpp"

#include <mutex>
#include <unordered_map>

namespace sirius::telemetry {

namespace {

struct probe_registry {
  std::mutex mutex;
  std::unordered_map<uint64_t, quent_data_batch_probe*> probes;
};

probe_registry& registry()
{
  static probe_registry instance;
  return instance;
}

/// Calls @p fn with batch @p batch_id's probe, under the registry's lock so the probe cannot go.
template <typename Fn>
void with_probe(uint64_t batch_id, Fn&& fn) noexcept
{
  auto& r = registry();
  std::lock_guard lock(r.mutex);
  if (auto const it = r.probes.find(batch_id); it != r.probes.end()) { fn(*it->second); }
}

}  // namespace

namespace detail {

void register_batch_probe(uint64_t batch_id, quent_data_batch_probe* probe) noexcept
{
  auto& r = registry();
  try {
    std::lock_guard lock(r.mutex);
    r.probes.insert_or_assign(batch_id, probe);
  } catch (...) {
    SIRIUS_LOG_WARN("data batch probe {} was not registered", batch_id);
  }
}

void unregister_batch_probe(uint64_t batch_id, quent_data_batch_probe const* probe) noexcept
{
  auto& r = registry();
  std::lock_guard lock(r.mutex);
  if (auto const it = r.probes.find(batch_id); it != r.probes.end() && it->second == probe) {
    r.probes.erase(it);
  }
}

}  // namespace detail

void batch_in_transit(std::uint64_t batch_id,
                      cucascade::idata_representation const& source,
                      cucascade::memory::memory_space const& target) noexcept
{
  with_probe(batch_id,
             [&](quent_data_batch_probe& probe) { probe.conversion_started(source, &target); });
}

void batch_stationary(std::uint64_t batch_id, cucascade::idata_representation const& data) noexcept
{
  with_probe(batch_id, [&](quent_data_batch_probe& probe) { probe.data_replaced(data); });
}

}  // namespace sirius::telemetry
