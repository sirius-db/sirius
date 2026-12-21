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

  // Whole compressed inputs also occupy device space. Estimate one parallel
  // position at the query's soft share. This is NOT a per-group refusal line.
  uint64_t input_target(uint64_t workspace, size_t live) const
  {
    auto soft = std::min({stop, trigger, limit_share});
    return std::min(workspace, std::max<uint64_t>(1, soft / std::min(execution_slots, live)));
  }

  struct file_budget {
    size_t live_groups;
    uint64_t handles;
  };

  struct statement_files {
    file_budget independent, merge;
  };

  // SDK index reads serialize per DV plan. Protect one index open per
  // plan in addition to local data opens (buffered and direct).
  statement_files source_handles(
    uint64_t free, size_t queries, size_t scans, size_t dv, size_t merges, size_t merge_files) const
  {
    if (!queries || !scans || merges > scans || dv > scans - merges || !merge_files)
      throw std::invalid_argument("Invalid Paimon file handle consumers");
    auto total = free / queries;
    if (total < dv || (total - dv) / scans < 2)
      throw std::invalid_argument("Insufficient Paimon file handle headroom");
    total -= dv;
    auto raw       = scans - merges;
    auto peak      = memory::saturating_mul(2, merge_files);
    auto positions = memory::saturating_add(execution_slots, window);
    // Do not let a smaller concurrent prefix split a single merge group.
    // Give each merge scan up to its worst single open before sharing spare
    // capacity, always leaving one data open for each independent scan.
    statement_files result{};
    if (merges) {
      auto each    = std::max(total / scans, std::min<uint64_t>(peak, (total - 2 * raw) / merges));
      auto live    = std::min(positions, std::max<size_t>(1, each / peak));
      result.merge = {live, each / live};
      total -= each * merges;
    }
    if (raw) {
      auto each          = total / raw;
      auto live          = std::min<uint64_t>(positions, each / 2);
      result.independent = {live, each / live};
    }
    return result;
  }
};

inline paimon_resources resolve_paimon_resources(
  std::span<cucascade::memory::memory_space_config const> spaces,
  int queries,
  int pipeline_workers,
  int metadata_workers,
  scan_manager::preparation_config const& preparation,
  uint64_t host_block,
  size_t downgrade_workers_per_gpu,
  auto const& block_for_node)
{
  if (queries <= 0 || pipeline_workers <= 0 || !host_block)
    throw std::invalid_argument("Invalid Paimon engine limits");
  auto const options       = preparation.resolve(metadata_workers);
  constexpr auto unlimited = std::numeric_limits<uint64_t>::max();
  uint64_t host = unlimited, hard = unlimited, stop = unlimited, trigger = unlimited;
  // Each GPU executor can place spills on any HOST space. Protect one
  // allocator chunk per concurrent worker, including demand-driven spills
  // when just the monitor is disabled. Existing threshold slack counts.
  auto devices = static_cast<size_t>(std::count_if(spaces.begin(), spaces.end(), [](auto const& s) {
    return std::holds_alternative<cucascade::memory::gpu_memory_space_config>(s);
  }));
  auto workers = memory::saturating_mul(devices, downgrade_workers_per_gpu);
  for (auto const& space : spaces) {
    if (auto gpu = std::get_if<cucascade::memory::gpu_memory_space_config>(&space)) {
      hard    = std::min<uint64_t>(hard, gpu->reservation_limit());
      stop    = std::min<uint64_t>(stop, gpu->downgrade_stop_threshold());
      trigger = std::min<uint64_t>(trigger, gpu->downgrade_trigger_threshold());
    } else if (auto cpu = std::get_if<cucascade::memory::host_memory_space_config>(&space)) {
      // Configured bytes may be rounded up by the actual allocator.
      auto chunks = memory::saturating_mul(workers, block_for_node(cpu->numa_id));
      auto limit  = cpu->reservation_limit();
      host        = std::min<uint64_t>({host,
                                        limit - std::min(limit, chunks),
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
  size_t floors{}, largest{}, pools{}, extra{};
  void add_scan(size_t pool, size_t group, size_t live = SIZE_MAX)
  {
    if (!live) throw std::invalid_argument("Missing Paimon group capacity");
    extra   = memory::saturating_add(extra, live - 1);
    pools   = memory::saturating_add(pools, pool);
    floors  = memory::saturating_add(floors, memory::saturating_add(pool, group));
    largest = std::max(largest, group);
  }
  uint64_t group_limit(uint64_t requested) const
  {
    if (requested <= pools)
      throw std::invalid_argument("Paimon HOST share cannot fund scan pools and input");
    return requested - pools;
  }
  uint64_t bytes(paimon_resources const& resources) const
  {
    auto shared =
      std::min(extra, memory::saturating_add(resources.execution_slots, resources.window - 1));
    return std::min<uint64_t>(
      resources.host, memory::saturating_add(floors, memory::saturating_mul(largest, shared)));
  }
};
}  // namespace sirius::planner
