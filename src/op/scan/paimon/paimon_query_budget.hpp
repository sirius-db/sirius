// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/paimon_append_plan.hpp"
#include "scan_manager/preparation_ledger.hpp"

#include <algorithm>
#include <chrono>
#include <mutex>
#include <optional>
#include <string>
#include <system_error>
#include <utility>

namespace sirius::op::scan {

// One per statement attempt. Slot numbers are local to this query. The caller
// supplies the actual reservation owner and one coordinator for all scans.
//
// Protocol: charge host_request() once per slot in the statement envelope,
// call prepare() with the same ledger for every slot, then pass reserve_pool()
// to the planner. register_plan() reserves each scan's largest indivisible
// unit before any group starts; only the remaining capacity is shared. Unused
// slot allowance returns to the budget; an open pool keeps its full grant
// unless shrink_pool() tightens a sealed non-DV scan to its retained bytes
// before registration. Credits cover declared sizes only and do not cap
// physical memory use.
class paimon_query_budget {
 public:
  struct scan_limit {
    uint64_t pool_bytes, host_bytes, device_bytes;
    // A handle allowance covers all groups through final retirement.
    size_t max_live_groups{SIZE_MAX};
  };

  // hard is the physical single-group limit. Share the other thresholds
  // across queries before construction. UINT64_MAX means no user override.
  struct device_limits {
    uint64_t hard, stop, trigger, strict, limit_share;
  };
  struct availability {
    uint64_t host_bytes, device_bytes;
    size_t window;
    // Sizing estimate across execution and preparation, including this group.
    // Zero still requires a minimum claim to register a waiter.
    size_t positions;
    uint64_t dv_bytes{};
  };
  struct scan_statistics {
    size_t peak_query_dv_jobs{};
    uint64_t pending_count{}, retry_count{}, wait_ns{};
    uint64_t peak_live{}, peak_host_bytes{}, peak_device_bytes{}, peak_dv_bytes{};
    // Pending registrations consumed by a gate notification, including cancellation.
    uint64_t wake_count{};
  };
  struct plan_limit {
    // Protect one largest indivisible unit per scan, not one maximum packed
    // group per window slot. Borrowing requires running or parallel queued work.
    uint64_t max_h{}, max_g{}, window_host_bytes{};
    size_t window{};
    // Immutable layouts for the entire scan, excluded from h and the window.
    uint64_t resident_bytes{};
    // Already paid for inside the scan pool. Independent preparation can
    // use the window before the first GPU task starts.
    uint64_t dv_capacity_bytes{};
    bool parallel_preparation{}, trace{};
    // Every admissible group, including packed prefixes, charges at least
    // this many device bytes per HOST byte. Zero means no proof.
    uint64_t device_per_host{};
  };

  paimon_query_budget(uint64_t host,
                      device_limits device,
                      std::vector<scan_limit> const& scans,
                      size_t max_inflight_dv_jobs = 0)
    : state_(std::make_shared<state>())
  {
    if (scans.empty()) throw std::invalid_argument("Missing Paimon scans");
    // Zero leaves concurrency controlled by the pools and preparation windows.
    state_->dv_job_limit = max_inflight_dv_jobs;
    state_->host_limit   = host;
    state_->device       = device;
    for (auto limit : scans) {
      if (!limit.pool_bytes || !limit.host_bytes || !limit.device_bytes || !limit.max_live_groups ||
          limit.pool_bytes > host)
        throw paimon_planning_error(paimon_refusal::limit, "Invalid Paimon planning envelope");
      host -= limit.pool_bytes;
      state_->slots.push_back({limit});
    }
    state_->free_host = host;
  }

  // The statement ledger sums retained requests. Charge the envelope once.
  uint64_t host_request(size_t index) const
  {
    if (index >= state_->slots.size()) throw std::out_of_range("Invalid Paimon slot");
    return index == 0 ? state_->host_limit : 0;
  }

  // Run in preparation_request::prepare. The ledger still owns the grant
  // when bind plans each scan. Only live plans and groups extend its lifetime.
  void prepare(scan_manager::preparation_ledger const& ledger) const
  {
    auto backing = ledger.reservation_lifetime();
    if (!backing || ledger.granted_capacity() < state_->host_limit)
      throw std::logic_error("Missing or undersized Paimon statement reservation");
    std::lock_guard lock(state_->mutex);
    state_->check_live();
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
    state_->check_live();
    if (!bytes || bytes > scan.limit.pool_bytes)
      throw paimon_planning_error(paimon_refusal::limit, "Paimon planning pool exceeds scan limit");
    if (state_->backing) backing = state_->backing->lock();
    if (!backing) throw std::logic_error("Inactive Paimon reservation");
    // A pool is never retried on a group wakeup, even after the plan retires.
    if (scan.planned || scan.registered) throw std::logic_error("Paimon scan slot planned twice");
    auto claim = std::make_shared<pool_claim>(std::move(backing));
    // No SDK allocation can exceed the pool size actually granted to this slot.
    state_->free_host += scan.limit.pool_bytes - bytes;
    scan.pool             = claim;
    scan.limit.pool_bytes = bytes;
    scan.planned          = true;
    return claim;
  }

  // Return unused planning-pool credit for a sealed non-DV scan after its
  // pool limit has been lowered to retained_bytes and before register_plan().
  // The pool claim stays alive through the last plan or split consumer.
  void shrink_pool(size_t index, uint64_t retained_bytes) const
  {
    std::lock_guard lock(state_->mutex);
    state_->check_live();
    auto& scan = state_->slots.at(index);
    if (!scan.planned || scan.registered || scan.pool_shrunk || scan.pool.expired() ||
        retained_bytes > scan.limit.pool_bytes)
      throw std::logic_error("Invalid Paimon planning pool shrink");
    state_->free_host += scan.limit.pool_bytes - retained_bytes;
    scan.limit.pool_bytes = retained_bytes;
    scan.pool_shrunk      = true;
  }

  // Before constructing any layouts, charge their combined construction
  // peak against the statement grant. The planning pool is already accounted
  // for. Share its lifetime handle, never its reserved bytes. On failure the
  // caller rolls back the entire attempt, just as for a failed plan.
  std::shared_ptr<void const> reserve_resident(size_t index, uint64_t peak_bytes) const
  {
    std::shared_ptr<pool_claim> pool;
    std::lock_guard lock(state_->mutex);
    state_->check_live();
    auto& scan = state_->slots.at(index);
    pool       = scan.pool.lock();
    if (!pool || scan.registered || scan.layout_peak || !peak_bytes)
      throw std::logic_error("Invalid Paimon layout reservation");
    if (peak_bytes > state_->free_host)
      throw paimon_planning_error(paimon_refusal::limit, "Paimon layout peak exceeds host grant");
    state_->free_host -= peak_bytes;
    scan.layout_peak = peak_bytes;
    return pool;
  }

  // All sources in this attempt share the coordinator's weak gate.
  void bind_wakeup(scan_manager::preparation_wakeup wake) const
  {
    std::lock_guard lock(state_->mutex);
    state_->wake = std::move(wake);
  }

  // Register once per scan, including {} for a scan with no groups. No
  // source may publish before the last plan establishes the actual floors.
  // Once the widest unit is known, the caller may tighten the live handle
  // limit. Running and retiring groups still own their slots.
  void register_plan(size_t index, plan_limit bounds, size_t max_live_groups = SIZE_MAX) const
  {
    std::lock_guard lock(state_->mutex);
    state_->check_live();
    state_->cancelled = true;  // A failed registration invalidates the entire attempt.
    auto& scan        = state_->slots.at(index);
    if (scan.registered) throw std::logic_error("Duplicate Paimon plan");
    if (!max_live_groups)
      throw paimon_planning_error(paimon_refusal::limit, "Zero Paimon live group limit");
    scan.limit.max_live_groups = std::min(scan.limit.max_live_groups, max_live_groups);
    if (bounds.resident_bytes > scan.layout_peak || (scan.layout_peak && !bounds.resident_bytes))
      throw std::logic_error("Paimon layout charge does not match reservation");
    // Construction temporaries are gone. Only this scan's unneeded peak
    // allowance returns to the shared balance. No physical grant is released.
    state_->free_host += scan.layout_peak - bounds.resident_bytes;
    // An unbound empty scan never opens a pool. Registration closes this slot
    // to reserve_pool, so the allowance can be used by the remaining scans.
    if (!scan.planned) { state_->free_host += scan.limit.pool_bytes; }
    if (bounds.dv_capacity_bytes &&
        (!scan.planned || bounds.dv_capacity_bytes > scan.limit.pool_bytes))
      throw paimon_planning_error(paimon_refusal::limit, "DV capacity exceeds Paimon pool");
    if (bounds.max_h || bounds.max_g || bounds.window_host_bytes || bounds.window ||
        bounds.resident_bytes) {
      if (!bounds.max_h || !bounds.max_g || !bounds.window ||
          bounds.window_host_bytes < bounds.max_h || scan.pool.expired())
        throw std::logic_error("Incomplete Paimon plan bounds");
      if (bounds.max_h > scan.limit.host_bytes || bounds.max_g > scan.limit.device_bytes ||
          bounds.max_g > state_->device.hard)
        throw paimon_planning_error(paimon_refusal::limit, "Paimon unit exceeds scan limit");
    }
    scan.bounds     = bounds;
    scan.registered = true;
    state_->max_g   = std::max(state_->max_g, bounds.max_g);
    if (++state_->registered == state_->slots.size()) {
      auto const& d = state_->device;
      auto soft     = std::min({d.limit_share, d.stop, remaining(d.trigger, state_->max_g)});
      // Preserve room for the largest admitted group at the trigger. Even
      // below the soft target the indivisible floors still make progress.
      auto group_cap = std::max(state_->max_g, remaining(d.trigger, soft));
      auto strict    = d.strict;
      for (auto const& s : state_->slots) {
        // No groups can start during binding. Charge execution floors only
        // after every layout has released its construction scratch.
        if (s.bounds.max_h > state_->free_host)
          throw paimon_query_floor_error(
            "Cannot protect Paimon scan progress: required_host_bytes=" +
            std::to_string(s.bounds.max_h) +
            " available_host_bytes=" + std::to_string(state_->free_host));
        state_->free_host -= s.bounds.max_h;
        soft = remaining(soft, s.bounds.max_g);
        if (d.strict != UINT64_MAX) {
          if (s.bounds.max_g > strict)
            throw paimon_query_floor_error("Paimon floors exceed query limit");
          strict -= s.bounds.max_g;
        }
      }
      state_->free_device = std::min(soft, strict);
      // Seal permanent ceilings once. The shared balances already exclude
      // all floors, so adding back one scan's floor cannot overflow.
      for (auto& s : state_->slots) {
        s.limit.host_bytes = std::min(
          {s.limit.host_bytes, s.bounds.window_host_bytes, s.bounds.max_h + state_->free_host});
        s.limit.device_bytes =
          std::min({s.limit.device_bytes, d.hard, group_cap, s.bounds.max_g + state_->free_device});
      }
    }
    state_->cancelled = false;
  }

  // Called at the end of binding, before any work is published. Only tighten
  // logical credit. The caller may keep the original backing if a smaller
  // reservation is unavailable. host_request() remains the admission request.
  std::optional<uint64_t> tighten_host_after_bind() const
  {
    std::lock_guard lock(state_->mutex);
    state_->check_live();
    if (state_->registered != state_->slots.size()) return std::nullopt;

    // Each live group holds both charges through retirement. Bound each
    // scan's private device floor separately, then count shared device
    // credit once at the weakest ratio. Subtract from the original surplus
    // to avoid overflow even when the device floors cannot be summed.
    auto ceil_div    = [](uint64_t n, uint64_t d) { return n / d + (n % d != 0); };
    auto unused      = state_->free_host;
    uint64_t weakest = 0;
    for (auto const& scan : state_->slots) {
      auto const& b = scan.bounds;
      if (!b.max_h) continue;
      auto const k = b.device_per_host;
      if (scan.live || !k || k > b.max_g / b.max_h) return std::nullopt;
      weakest = weakest ? std::min(weakest, k) : k;
      unused  = remaining(unused, ceil_div(b.max_g, k) - b.max_h);
    }
    if (weakest) unused = remaining(unused, ceil_div(state_->free_device, weakest));
    if (!unused) return std::nullopt;
    state_->free_host -= unused;
    return state_->host_limit - unused;
  }

  void require_ready() const
  {
    std::lock_guard lock(state_->mutex);
    state_->check_ready();
  }

  void cancel() const
  {
    scan_manager::preparation_wakeup wake;
    {
      std::lock_guard lock(state_->mutex);
      state_->cancelled = true;
      for (auto& scan : state_->slots)
        scan.end_wait(false);
      wake = state_->take_wake(nullptr, false, false, true, true);
    }
    wake();
  }

  // A sizing hint only. A concurrent claim or execution exit can invalidate
  // it. Always reserve, retrying the indivisible unit before parking.
  availability available(size_t index) const
  {
    std::lock_guard lock(state_->mutex);
    state_->check_ready();
    auto const& scan = state_->slots.at(index);
    if (scan.bounds.window && scan.pool.expired()) throw std::logic_error("Inactive Paimon scan");
    return state_->capacity(scan);
  }

  // Count from a refused claim until the next attempt (including immediate
  // shrink retries) or cancellation. This is elapsed time per source.
  scan_statistics statistics(size_t index) const
  {
    std::lock_guard lock(state_->mutex);
    auto const& scan = state_->slots.at(index);
    auto stats       = scan.stats;
    stats.wait_ns += scan.elapsed_wait();
    stats.peak_query_dv_jobs = state_->peak_dv_jobs;
    return stats;
  }

  // A pending claim leaves both balances and the caller's cursor untouched.
  std::shared_ptr<void const> reserve_group(size_t index,
                                            uint64_t host,
                                            uint64_t device,
                                            scan_manager::preparation_stop_token stop = {},
                                            uint64_t dv_bytes                         = 0) const
  {
    std::shared_ptr<pool_claim> pool;
    std::lock_guard lock(state_->mutex);
    check_paimon_stop(stop);
    state_->check_ready();
    auto& scan    = state_->slots.at(index);
    auto const& b = scan.bounds;
    scan.end_wait(true);
    if (!host || !device || host > scan.limit.host_bytes || device > scan.limit.device_bytes ||
        dv_bytes > b.dv_capacity_bytes)
      throw paimon_planning_error(paimon_refusal::limit, "Paimon group exceeds plan bounds");
    if (b.device_per_host && device / host < b.device_per_host)
      throw std::logic_error("Paimon group violates its device to HOST bound");
    pool = scan.pool.lock();
    if (!pool || !state_->wake) throw std::logic_error("Inactive Paimon scan");
    auto room = state_->capacity(scan);
    if (host > room.host_bytes || device > room.device_bytes || dv_bytes > room.dv_bytes) {
      if (b.trace) {
        ++scan.stats.pending_count;
        scan.wait_start = std::chrono::steady_clock::now();
      }
      if (host > room.host_bytes || device > room.device_bytes) {
        scan.pending = true;
      } else {
        scan.pending_dv = true;
      }
      return {};
    }
    auto h = shared_bytes(scan.host, host, b.max_h);
    auto g = shared_bytes(scan.device, device, b.max_g);
    // The private deleter identifies the original erased lease. If control
    // block allocation fails it deletes an uncharged claim without relocking.
    auto* claim = new group_claim{state_, pool, index, host, device, dv_bytes};
    std::shared_ptr<void const> result(claim, release_group{claim});
    state_->free_host -= h;
    state_->free_device -= g;
    scan.host += host;
    scan.device += device;
    ++scan.live;
    ++scan.queued;
    scan.queued_host += host;
    if (dv_bytes) {
      scan.dv += dv_bytes;
      ++state_->dv_jobs;
      state_->peak_dv_jobs = std::max(state_->peak_dv_jobs, state_->dv_jobs);
    }
    if (b.trace) {
      auto& stats             = scan.stats;
      stats.peak_live         = std::max<uint64_t>(stats.peak_live, scan.live);
      stats.peak_host_bytes   = std::max(stats.peak_host_bytes, scan.host);
      stats.peak_device_bytes = std::max(stats.peak_device_bytes, scan.device);
      stats.peak_dv_bytes     = std::max(stats.peak_dv_bytes, scan.dv);
    }
    // A smaller immediate retry may succeed before any credit is returned.
    // An unmasked group does not satisfy an earlier DV wait on the same scan.
    scan.pending = false;
    if (dv_bytes) scan.pending_dv = false;
    claim->charged = true;
    return result;
  }

  // After the last SDK mask has been destroyed. This does not retire the
  // host bitmap, GPU bytes, or preparation slot. Duplicate calls are harmless.
  static void notify_prepared(std::shared_ptr<void const> const& lease)
  {
    auto* claim = get_claim(lease);
    if (!claim) throw std::logic_error("Invalid Paimon group lease");
    scan_manager::preparation_wakeup wake;
    {
      std::lock_guard lock(claim->owner->mutex);
      if (!claim->dv) return;
      auto& scan        = claim->owner->slots[claim->index];
      auto const shared = claim->release_dv(scan);
      wake              = claim->owner->take_wake(&scan, false, true, false, shared);
    }
    wake();
  }

  // Only the first full execution grant frees a preparation slot. The bytes
  // stay charged through execution and retirement, including retries.
  static void notify_started(std::shared_ptr<void const> const& lease)
  {
    auto* original = get_claim(lease);
    if (!original) throw std::logic_error("Invalid Paimon group lease");
    auto& claim = *original;
    scan_manager::preparation_wakeup wake;
    {
      std::lock_guard lock(claim.owner->mutex);
      if (claim.owner->cancelled || claim.stage != execution::queued) return;
      claim.stage       = execution::running;
      auto& scan        = claim.owner->slots[claim.index];
      bool const had_dv = claim.dv != 0;
      auto const shared = claim.release_dv(scan);
      --scan.queued;
      scan.queued_host -= claim.host;
      ++scan.running;
      wake = claim.owner->take_wake(&scan, true, had_dv, false, shared);
    }
    wake();
  }

  // Called by the executor's scope guard, also on exceptions. No queued
  // slot or byte becomes available here. Retirement is a separate event.
  static void notify_finished(std::shared_ptr<void const> const& lease) noexcept
  {
    auto* claim = get_claim(lease);
    if (!claim) return;
    std::lock_guard lock(claim->owner->mutex);
    if (claim->stage != execution::running) return;
    claim->stage = execution::finished;
    --claim->owner->slots[claim->index].running;
  }

 private:
  enum class execution { queued, running, finished };
  struct pool_claim {
    std::shared_ptr<void const> backing;
  };
  struct slot {
    scan_limit limit;
    std::weak_ptr<pool_claim> pool{};
    bool planned = false, pool_shrunk = false, registered = false, pending = false,
         pending_dv = false;
    plan_limit bounds{};
    size_t queued{}, running{}, live{};
    uint64_t layout_peak{}, queued_host{}, host{}, device{}, dv{};
    scan_statistics stats{};
    std::optional<std::chrono::steady_clock::time_point> wait_start{};
    bool take_pending(bool non_dv, bool dv_ready)
    {
      bool const woke_non_dv = non_dv && std::exchange(pending, false);
      bool const woke_dv     = dv_ready && std::exchange(pending_dv, false);
      if (!woke_non_dv && !woke_dv) return false;
      if (bounds.trace) ++stats.wake_count;
      return true;
    }
    uint64_t elapsed_wait() const
    {
      using namespace std::chrono;
      return wait_start ? duration_cast<nanoseconds>(steady_clock::now() - *wait_start).count() : 0;
    }
    void end_wait(bool retry)
    {
      if (!wait_start) return;
      stats.wait_ns += elapsed_wait();
      if (retry) ++stats.retry_count;
      wait_start.reset();
    }
  };
  struct state {
    std::mutex mutex;
    std::vector<slot> slots;
    device_limits device{};
    size_t registered{};
    size_t dv_job_limit{}, dv_jobs{}, peak_dv_jobs{};
    uint64_t host_limit{}, free_host{}, free_device{}, max_g{};
    std::optional<std::weak_ptr<void const>> backing;
    std::optional<scan_manager::preparation_wakeup> wake;
    bool cancelled = false;

    availability capacity(slot const& scan) const
    {
      auto const& b   = scan.bounds;
      auto slots_left = scan.limit.max_live_groups - scan.live;
      auto window     = std::min(b.window - scan.queued, slots_left);
      if (!window) return {};
      // Protect an idle scan's first unit. A retiring group alone does
      // not authorize borrowing. A parallel source can fill its queue.
      auto dv = dv_job_limit && dv_jobs >= dv_job_limit ? 0 : b.dv_capacity_bytes - scan.dv;
      if (!scan.running && !(b.parallel_preparation && scan.queued)) {
        if (scan.host) return {};
        return {b.max_h, b.max_g, 1, 1, dv};
      }
      auto host = remaining(b.max_h, scan.host) + free_host;
      auto gpu  = remaining(b.max_g, scan.device) + free_device;
      auto h    = std::min({scan.limit.host_bytes, b.window_host_bytes - scan.queued_host, host});
      auto g    = std::min(scan.limit.device_bytes, gpu);
      // Divide the entire usable balance, before per-group caps. A smaller
      // unit may still fit when less than one full floor remains.
      size_t positions = 0;
      if (h && g) {
        auto units = std::min(host / b.max_h, gpu / b.max_g);
        positions  = std::min<uint64_t>(slots_left, std::max<uint64_t>(1, units));
      }
      return {h, g, window, positions, dv};
    }
    void check_live() const
    {
      if (cancelled) throw std::system_error(std::make_error_code(std::errc::operation_canceled));
    }
    void check_ready() const
    {
      check_live();
      if (registered != slots.size()) throw std::logic_error("Missing Paimon plan");
    }
    // Pending registration and notification share the claim mutex. A start
    // only frees this slot. Shared credit can unblock any scan on the same
    // coordinator, whose generation covers notifications before it parks.
    scan_manager::preparation_wakeup take_wake(
      slot* origin, bool local_non_dv, bool local_dv, bool shared_non_dv, bool shared_dv)
    {
      bool waiting = false;
      for (auto& scan : slots) {
        bool const is_origin = (&scan == origin);
        bool const non_dv    = shared_non_dv || (is_origin && local_non_dv);
        bool const dv_ready  = shared_dv || (is_origin && local_dv);
        if (non_dv || dv_ready) waiting |= scan.take_pending(non_dv, dv_ready);
      }
      return waiting ? *wake : scan_manager::preparation_wakeup{};
    }
  };
  static uint64_t remaining(uint64_t limit, uint64_t bytes)
  {
    return limit - std::min(limit, bytes);
  }
  static uint64_t shared_bytes(uint64_t used, uint64_t bytes, uint64_t floor)
  {
    return remaining(bytes, remaining(floor, used));
  }
  struct group_claim {
    std::shared_ptr<state> owner;
    std::shared_ptr<pool_claim> pool;
    size_t index;
    uint64_t host, device, dv;
    bool charged    = false;
    execution stage = execution::queued;

    // Under the claim lock. Only a saturated query limit blocks other scans.
    bool release_dv(slot& scan)
    {
      if (!dv) return false;
      scan.dv -= std::exchange(dv, 0);
      bool shared = owner->dv_jobs == owner->dv_job_limit;
      --owner->dv_jobs;
      return shared;
    }

    ~group_claim()
    {
      if (!charged) return;
      scan_manager::preparation_wakeup wake;
      {
        std::lock_guard lock(owner->mutex);
        auto& scan = owner->slots[index];
        if (stage == execution::running) --scan.running;
        if (stage == execution::queued) {
          --scan.queued;
          scan.queued_host -= host;
        }
        bool const had_dv = dv != 0;
        auto const shared = release_dv(scan);
        --scan.live;
        scan.host -= host;
        scan.device -= device;
        auto h = shared_bytes(scan.host, host, scan.bounds.max_h);
        auto g = shared_bytes(scan.device, device, scan.bounds.max_g);
        owner->free_host += h;
        owner->free_device += g;
        wake = owner->take_wake(&scan, true, had_dv, (h || g), shared);
      }
      wake();
    }
  };
  struct release_group {
    group_claim* claim;
    void operator()(group_claim* p) const noexcept { delete p; }
  };
  static group_claim* get_claim(std::shared_ptr<void const> const& lease) noexcept
  {
    auto tag = std::get_deleter<release_group>(lease);
    return tag && tag->claim == lease.get() ? tag->claim : nullptr;
  }
  std::shared_ptr<state> state_;
};
}  // namespace sirius::op::scan
