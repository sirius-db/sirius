// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "memory/size_arithmetic.hpp"
#include "planner/paimon_merge_limits.hpp"
#include "scan_manager/preparation_ledger.hpp"
#include "scan_manager/preparation_options.hpp"

#include <cucascade/memory/config.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <variant>

namespace sirius::planner {
// Bound cancellation latency at the same cadence during HOST and SDK planning waits.
inline constexpr auto paimon_interrupt_poll = std::chrono::milliseconds{10};

// Only a live shortfall which would fit at full capacity is eligible for a retry.
struct paimon_host_contention final : scan_manager::preparation_resource_error {
  paimon_host_contention(char const* message, uint64_t minimum)
    : preparation_resource_error(message, false), minimum_available(minimum)
  {
  }
  uint64_t const minimum_available;
};

struct paimon_host_guard {
  int node;
  uint64_t minimum;

  // Planning may overlap even with a single execution slot. Check after
  // the allocator counts this grant and before any SDK plan is built.
  void check(int actual_node, uint64_t available) const
  {
    if (actual_node != node || available < minimum)
      throw scan_manager::preparation_resource_error(
        "Paimon HOST headroom changed during admission", true);
  }
};

// Resolved engine limits, before file planning. Only paimon_query_budget owns live claims.
struct paimon_resources {
  uint64_t host, hard, stop, trigger, limit_share;
  size_t execution_slots, window;

  size_t downgrade_workers, metadata_workers;
  uint64_t block;
  size_t disk_workers;
  uint64_t protected_host;

  paimon_host_guard after_grant(int node, uint64_t requested) const
  {
    // host is block aligned. Round the remainder down just as the ledger
    // rounds the request up. Other query slots may consume their shares.
    return {node, protected_host + (host - requested) / block * block};
  }

  struct file_budget {
    size_t live_groups;
    uint64_t handles;

    // MERGE starts with the scan's entire allowance. Only the SDK knows
    // the widest indivisible split. Running and retiring groups also own FDs.
    file_budget for_merge(size_t width) const
    {
      if (!width || !live_groups || width > handles / 2)
        throw std::invalid_argument("Invalid Paimon MERGE handle demand");
      auto live = std::min<uint64_t>(live_groups, handles / 2 / width);
      return {live, handles / live};
    }
  };

  struct statement_files {
    file_budget independent, merge;
    uint64_t reserved, query_limit;
  };

  // Share process resources across attempts and statement credits across
  // scans. A one-job window permits progress even when workers must take turns.
  size_t preparation_window(
    size_t cpus, size_t threads, size_t queries, size_t scans, size_t jobs) const
  {
    if (!queries || !scans) throw std::invalid_argument("Invalid Paimon preparation consumers");
    auto workers = std::min({metadata_workers, cpus, threads}) / queries;
    if (jobs) workers = std::min(workers, jobs);
    return std::max<size_t>(1, std::min(window, workers / scans));
  }

  uint64_t sdk_pool_divisor(size_t scans) const
  {
    auto inputs = memory::saturating_add(scans, memory::saturating_add(execution_slots, window));
    auto downstream = memory::saturating_add(execution_slots, downgrade_workers);
    return memory::saturating_add(scans, memory::saturating_add(inputs, downstream));
  }

  // After full-capacity admission succeeds, the spill block and at least
  // one byte per share must fit in whole blocks outside protected headroom.
  uint64_t minimum_host_available(size_t scans) const
  {
    auto const blocks = 1 + (sdk_pool_divisor(scans) - 1) / block;
    return protected_host + block + blocks * block;
  }

  // A plan and its DV jobs share one pool. More preparation workers must
  // not multiply the upfront reservation before we know the file count.
  uint64_t sdk_pool(size_t scans) const
  {
    if (!scans || host <= block) throw std::invalid_argument("Invalid Paimon SDK budget");
    auto share = (host - block) / sdk_pool_divisor(scans);
    if (!share) throw std::invalid_argument("Insufficient Paimon SDK share");
    return share;
  }

  // Protect the first index open per DV plan before sharing data opens.
  statement_files source_handles(
    uint64_t free, size_t queries, size_t scans, size_t dv, size_t merges) const
  {
    if (!queries || !scans || merges > scans || dv > scans - merges)
      throw std::invalid_argument("Invalid Paimon file handle consumers");
    // Allow one open per pipeline and metadata worker. Both GPU and HOST
    // spill pools can open buffered and direct descriptors on DISK. Under
    // pressure, keep at least one spare and one local data open per scan.
    // The current snapshot already excludes all currently open descriptors.
    auto others = memory::saturating_add(
      execution_slots,
      memory::saturating_add(metadata_workers, memory::saturating_mul(2, disk_workers)));
    auto floor =
      memory::saturating_mul(queries, memory::saturating_add(dv, memory::saturating_mul(scans, 2)));
    if (free <= floor) throw std::invalid_argument("Insufficient Paimon file handle headroom");
    statement_files result{};
    // Protect a full compressed group before sharing surplus handles. Charging
    // the widest possible tiny-file group here would starve sibling scans.
    constexpr auto protected_opens = 2 * ((merge_host - merge_compressed) / merge_footer);
    static_assert(merge_host >= merge_compressed + merge_footer);
    auto protected_fd = memory::saturating_add(
      floor, memory::saturating_mul(queries, memory::saturating_mul(merges, protected_opens - 2)));
    result.reserved    = std::min<uint64_t>(others, free - std::min(free - 1, protected_fd));
    result.query_limit = (free - result.reserved) / queries;
    auto total         = result.query_limit - dv;
    auto raw           = scans - merges;
    auto positions     = memory::saturating_add(execution_slots, window);
    // Each nonempty group opens at least one file. Defer dividing the
    // MERGE allowance until the complete split widths are available.
    if (merges) {
      auto each =
        std::max(total / scans, std::min<uint64_t>(protected_opens, (total - 2 * raw) / merges));
      result.merge = {std::min(positions, each / 2), each};
      total -= each * merges;
    }
    if (raw) {
      auto each = total / raw;
      // With DV, each additional live position can also open its own
      // index. Keep this independent of completion / start ordering.
      auto live          = std::min<uint64_t>(positions, dv ? 1 + (each - 2) / 3 : each / 2);
      auto indexes       = dv ? live - 1 : 0;
      result.independent = {live, (each - indexes) / live};
    }
    return result;
  }

  // One statement reservation, before SDK planning. Budget a share for
  // downstream execution and spills alongside the scan positions. Only the
  // ledger rounds the request up. Keep at least one block outside it.
  uint64_t host_request(
    size_t scans, size_t merges, size_t live, uint64_t pool, uint64_t merge_group) const
  {
    auto pools = memory::saturating_mul(scans, pool);
    if (!scans || merges > scans || !live || pools >= host || host - pools <= block)
      throw std::invalid_argument("Paimon HOST share cannot fund pools, input and spill headroom");
    auto extra = memory::saturating_add(execution_slots, window - 1);
    // Merge layouts remain resident independently of open file leases.
    if (!merges) extra = std::min(extra, memory::saturating_mul(scans, live - 1));
    auto positions = memory::saturating_add(scans, extra);
    auto other     = memory::saturating_add(execution_slots, downgrade_workers);
    auto remaining = host - pools;
    auto share     = remaining / memory::saturating_add(positions, other);
    auto inputs    = std::min(remaining - block, memory::saturating_mul(share, positions));
    if (scans == merges) inputs = std::min(inputs, memory::saturating_mul(positions, merge_group));
    if (!inputs) throw std::invalid_argument("Insufficient Paimon HOST input share");
    return pools + inputs;
  }
};

// Upper bound for a single direct scan. Count all potentially releasable
// space, including other queries' reservations. Only the scan's own grant
// stays unavailable through materialization. Zero disables the proof.
inline uint64_t paimon_sort_capacity(std::span<cucascade::memory::memory_space_config const> spaces,
                                     uint64_t grant)
{
  if (!grant || spaces.size() != 2) return 0;
  uint64_t host = 0, gpu = 0;
  for (auto const& space : spaces) {
    if (auto g = std::get_if<cucascade::memory::gpu_memory_space_config>(&space))
      gpu = g->memory_capacity;
    if (auto h = std::get_if<cucascade::memory::host_memory_space_config>(&space))
      host = h->memory_capacity;
  }
  if (!gpu || grant > host || gpu > UINT64_MAX - host) return 0;
  return gpu + host - grant;
}

struct paimon_host_snapshot {
  int node;
  uint64_t available;
};

inline paimon_resources resolve_paimon_resources(
  std::span<cucascade::memory::memory_space_config const> spaces,
  int queries,
  int pipeline_workers,
  int metadata_workers,
  scan_manager::preparation_config const& preparation,
  uint64_t host_block,
  size_t downgrade_workers_per_space,
  auto const& block_for_node,
  paimon_host_snapshot target)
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
  auto workers = memory::saturating_mul(devices, downgrade_workers_per_space);
  size_t hosts = 0;
  bool disk    = false;
  uint64_t protected_host = 0;
  std::optional<uint64_t> available;
  for (auto const& space : spaces) {
    if (auto gpu = std::get_if<cucascade::memory::gpu_memory_space_config>(&space)) {
      hard    = std::min<uint64_t>(hard, gpu->reservation_limit());
      stop    = std::min<uint64_t>(stop, gpu->downgrade_stop_threshold());
      trigger = std::min<uint64_t>(trigger, gpu->downgrade_trigger_threshold());
    } else if (auto cpu = std::get_if<cucascade::memory::host_memory_space_config>(&space)) {
      ++hosts;
      // Configured bytes may be rounded up by the actual allocator.
      auto chunks = memory::saturating_mul(workers, block_for_node(cpu->numa_id));
      auto limit  = cpu->reservation_limit();
      auto room   = std::min<uint64_t>({limit - std::min(limit, chunks),
                                        cpu->downgrade_stop_threshold(),
                                        cpu->downgrade_trigger_threshold()});
      host        = std::min(host, room);
      if (cpu->numa_id == target.node) {
        // The allocator includes outstanding reservations in usage. Do not
        // subtract them again or divide the observed remainder by Q.
        auto capacity  = cpu->memory_capacity;
        auto used      = capacity - std::min<uint64_t>(capacity, target.available);
        available      = room - std::min(room, used);
        protected_host = capacity - room;
      }
    } else if (std::holds_alternative<cucascade::memory::disk_memory_space_config>(space)) {
      disk = true;
    }
  }
  if (!devices || !hard || !available || host == unlimited)
    throw std::invalid_argument("Paimon requires configured GPU and HOST resources");
  // The ledger rounds each retained request up. Bound the single statement request
  // by the last whole block fitting in the selected HOST space's query share.
  host = std::min(host / queries, *available);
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
      {options.lookahead_batches, static_cast<size_t>(metadata_workers), slots / 2 + slots % 2}),
    workers,
    static_cast<size_t>(metadata_workers),
    host_block,
    disk ? memory::saturating_mul(devices + hosts, downgrade_workers_per_space) : 0,
    protected_host};
}

}  // namespace sirius::planner
