// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/paimon_append_plan.hpp"
#include "scan_manager/preparation_ledger.hpp"

#include <algorithm>
#include <mutex>
#include <optional>
#include <utility>

namespace sirius::op::scan {

// One per statement attempt. Slot numbers are local to this query. The caller
// supplies the actual reservation owner and one coordinator for all scans.
class paimon_query_budget {
 public:
  struct scan_limit {
    uint64_t pool_bytes, host_bytes, device_bytes;
  };

  // Protect a planning pool and one maximum-sized group per scan. Only the
  // surplus can be borrowed, so a probe cannot starve the build side of a join.
  paimon_query_budget(uint64_t host, uint64_t device, std::vector<scan_limit> const& scans)
    : state_(std::make_shared<state>())
  {
    state_->host_limit = host;
    if (scans.empty()) throw std::invalid_argument("Missing Paimon scans");
    for (auto limit : scans) {
      if (!limit.pool_bytes || !limit.host_bytes || !limit.device_bytes ||
          limit.pool_bytes > host || limit.host_bytes > host - limit.pool_bytes ||
          limit.device_bytes > device)
        throw paimon_planning_error(paimon_refusal::limit,
                                    "Paimon query cannot admit one group per scan");
      host -= limit.pool_bytes + limit.host_bytes;
      device -= limit.device_bytes;
      state_->slots.push_back({limit});
    }
    state_->initial_host = state_->free_host = host;
    state_->free_device                      = device;
  }

  // Sum these retained requests in prepare_statement_resources exactly once.
  uint64_t host_request(size_t index) const
  {
    auto const& limit = state_->slots.at(index).limit;
    return limit.pool_bytes + limit.host_bytes + (index == 0 ? state_->initial_host : 0);
  }

  // Run in preparation_request::prepare. The ledger still owns the grant
  // when bind plans each scan. Only live plans and groups extend its lifetime.
  void prepare(scan_manager::preparation_ledger const& ledger) const
  {
    auto backing = ledger.reservation_lifetime();
    if (!backing || ledger.granted_capacity() < state_->host_limit)
      throw std::logic_error("Missing or undersized Paimon statement reservation");
    std::lock_guard lock(state_->mutex);
    if (state_->backing &&
        (state_->backing->owner_before(backing) || backing.owner_before(*state_->backing)))
      throw std::logic_error("Different statement reservations for Paimon scans");
    state_->backing = backing;
  }

  std::shared_ptr<void> reserve_pool(size_t index, uint64_t bytes) const
  {
    std::shared_ptr<void const> backing;
    std::lock_guard lock(state_->mutex);
    auto& scan = state_->slots.at(index);
    if (!bytes || bytes > scan.limit.pool_bytes)
      throw paimon_planning_error(paimon_refusal::limit, "Paimon planning pool exceeds scan limit");
    if (state_->backing) backing = state_->backing->lock();
    if (!backing) throw std::logic_error("Inactive Paimon reservation");
    // A pool is never retried on a group wakeup, even after the plan retires.
    if (scan.planned) throw std::logic_error("Paimon scan slot planned twice");
    auto claim   = std::make_shared<pool_claim>(std::move(backing));
    scan.pool    = claim;
    scan.planned = true;
    return claim;
  }

  // All sources in this attempt share the coordinator's weak gate.
  void bind_wakeup(scan_manager::preparation_wakeup wake) const
  {
    std::lock_guard lock(state_->mutex);
    state_->wake = std::move(wake);
  }

  // Called from try_claim_split before advancing the cursor. Empty means
  // pending. Pass the same claim into prepare and through final device use.
  std::shared_ptr<void const> reserve_group(size_t index,
                                            uint64_t host,
                                            uint64_t device,
                                            scan_manager::preparation_stop_token stop = {}) const
  {
    std::shared_ptr<pool_claim> pool;
    std::lock_guard lock(state_->mutex);
    check_paimon_stop(stop);
    auto& scan = state_->slots.at(index);
    if (!host || !device || host > scan.limit.host_bytes || device > scan.limit.device_bytes)
      throw paimon_planning_error(paimon_refusal::limit, "Paimon group exceeds scan limit");
    pool = scan.pool.lock();
    if (!pool || !state_->wake) throw std::logic_error("Inactive Paimon scan");
    auto h = shared_bytes(scan.host, host, scan.limit.host_bytes);
    auto d = shared_bytes(scan.device, device, scan.limit.device_bytes);
    if (h > state_->free_host || d > state_->free_device) {
      state_->pending = true;
      return {};
    }
    auto claim = std::make_shared<group_claim>(state_, std::move(pool), index, host, device);
    state_->free_host -= h;
    state_->free_device -= d;
    scan.host += host;
    scan.device += device;
    return claim;
  }

 private:
  struct pool_claim {
    std::shared_ptr<void const> backing;
  };
  struct slot {
    scan_limit limit;
    std::weak_ptr<pool_claim> pool{};
    bool planned = false;
    uint64_t host{}, device{};
  };
  struct state {
    std::mutex mutex;
    std::vector<slot> slots;
    uint64_t host_limit{}, initial_host{}, free_host{}, free_device{};
    std::optional<std::weak_ptr<void const>> backing;
    std::optional<scan_manager::preparation_wakeup> wake;
    bool pending = false;
  };
  // The change in max(used - floor, 0), computed without adding to used.
  static uint64_t shared_bytes(uint64_t used, uint64_t bytes, uint64_t floor)
  {
    return bytes - std::min(bytes, floor - std::min(used, floor));
  }
  struct group_claim {
    std::shared_ptr<state> owner;
    std::shared_ptr<pool_claim> pool;
    size_t index;
    uint64_t host, device;

    ~group_claim()
    {
      scan_manager::preparation_wakeup wake;
      {
        std::lock_guard lock(owner->mutex);
        auto& scan = owner->slots[index];
        scan.host -= host;
        scan.device -= device;
        owner->free_host += shared_bytes(scan.host, host, scan.limit.host_bytes);
        owner->free_device += shared_bytes(scan.device, device, scan.limit.device_bytes);
        if (std::exchange(owner->pending, false)) wake = *owner->wake;
      }
      wake();
    }
  };
  std::shared_ptr<state> state_;
};
}  // namespace sirius::op::scan
