// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "memory/size_arithmetic.hpp"
#include "scan_manager/preparation_options.hpp"

#include <cucascade/memory/config.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <variant>

namespace sirius::planner {
// Resolved engine limits, before file planning. Only paimon_query_budget owns live claims.
struct paimon_resources {
  uint64_t host, hard, stop, trigger, limit_share;
  size_t execution_slots, window;
};

inline paimon_resources resolve_paimon_resources(
  std::span<cucascade::memory::memory_space_config const> spaces,
  int queries,
  int pipeline_workers,
  int metadata_workers,
  scan_manager::preparation_config const& preparation,
  uint64_t host_block)
{
  if (queries <= 0 || pipeline_workers <= 0 || !host_block)
    throw std::invalid_argument("Invalid Paimon engine limits");
  auto const options       = preparation.resolve(metadata_workers);
  constexpr auto unlimited = std::numeric_limits<uint64_t>::max();
  uint64_t host = unlimited, hard = unlimited, stop = unlimited, trigger = unlimited;
  size_t devices = 0;
  for (auto const& space : spaces) {
    if (auto gpu = std::get_if<cucascade::memory::gpu_memory_space_config>(&space)) {
      ++devices;
      hard    = std::min<uint64_t>(hard, gpu->reservation_limit());
      stop    = std::min<uint64_t>(stop, gpu->downgrade_stop_threshold());
      trigger = std::min<uint64_t>(trigger, gpu->downgrade_trigger_threshold());
    } else if (auto cpu = std::get_if<cucascade::memory::host_memory_space_config>(&space)) {
      host = std::min<uint64_t>({host,
                                 cpu->reservation_limit(),
                                 cpu->downgrade_stop_threshold(),
                                 cpu->downgrade_trigger_threshold()});
    }
  }
  if (!devices || !hard || host == unlimited)
    throw std::invalid_argument("Paimon requires configured GPU and HOST resources");
  // The ledger rounds each retained request up. Bound the single statement request
  // by the last whole block fitting in the selected HOST space's query share.
  host /= queries;
  host -= host % host_block;
  if (!host) throw std::invalid_argument("Paimon HOST share cannot fund one block");
  auto const slots = memory::saturating_mul(devices, pipeline_workers);
  return {
    host,
    hard,
    stop / queries,
    trigger / queries,
    hard / queries,
    slots,
    std::min(
      {options.lookahead_batches, static_cast<size_t>(metadata_workers), slots / 2 + slots % 2})};
}

// One initial preparation per scan. The other K-1 waiting positions and
// the P running positions are shared across the statement.
struct paimon_host_request {
  size_t floors{}, largest{};
  void add_scan(size_t pool, size_t group)
  {
    floors  = memory::saturating_add(floors, memory::saturating_add(pool, group));
    largest = std::max(largest, group);
  }
  uint64_t bytes(paimon_resources const& resources) const
  {
    auto shared = memory::saturating_add(resources.execution_slots, resources.window - 1);
    return std::min<uint64_t>(
      resources.host, memory::saturating_add(floors, memory::saturating_mul(largest, shared)));
  }
};
}  // namespace sirius::planner
