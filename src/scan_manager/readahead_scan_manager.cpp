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

#include "scan_manager/readahead_scan_manager.hpp"

#include "log/logging.hpp"
#include "op/scan/gpu_ingestible_types.hpp"
#include "op/scan/parquet_gpu_ingestible.hpp"  // IWYU pragma: keep
#include "op/scan/table_scan/scan_contract.hpp"
#include "op/sirius_physical_operator.hpp"
#include "planner/query.hpp"
#include "planner/query_index.hpp"

#include <cucascade/cudf/datasource.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>

namespace sirius::scan_manager {

readahead_scan_manager::~readahead_scan_manager() { stop(); }

void readahead_scan_manager::prepare_for_query(const sirius::planner::query& query)
{
  _query_token     = sirius::value_of(query.query_id());
  _query_id        = query.query_id();
  auto scan_orders = query.get_scan_operators();

  size_t index = 0;
  for (auto* scan_op : scan_orders) {
    if (scan_op->type != op::SiriusPhysicalOperatorType::GPU_SCAN) { continue; }
    _operator_id_to_queue_index[scan_op->get_operator_id()] = index++;
    _ordered_work_queues.emplace_back(std::make_unique<prefetch_work_queue>());
    // Without this every queue reports operator 0, so every completion is
    // attributed to the wrong operator.
    _ordered_work_queues.back()->operator_id = scan_op->get_operator_id();
  }
}

void readahead_scan_manager::on_task_deployed(event::event_id_t,
                                              event::timestamp_t,
                                              query_id_t query_id,
                                              std::size_t,
                                              op::SiriusPhysicalOperatorType operator_type,
                                              int) noexcept
{
  if (query_id != _query_id) return;
  // A scan deployment means a pipeline thread is about to read for itself, and
  // prefetching alongside it only reorders the device queue.  Anything else is a
  // thread that went to compute instead, which is capacity the executor is not
  // about to use.
  if (operator_type == op::SiriusPhysicalOperatorType::GPU_SCAN) { return; }
  arm_prefetching();
}

void readahead_scan_manager::on_memory_downgrade_for_task(event::event_id_t,
                                                          event::timestamp_t,
                                                          query_id_t query_id,
                                                          std::size_t,
                                                          int,
                                                          std::size_t) noexcept
{
  if (query_id != _query_id) return;
  // The executor is spilling to make room, so the GPU does no work for the
  // duration and the device's IO path is unambiguously free.
  arm_prefetching();
}

void readahead_scan_manager::on_wait_for_memory_for_task(event::event_id_t,
                                                         event::timestamp_t,
                                                         query_id_t query_id,
                                                         std::size_t,
                                                         int,
                                                         std::size_t) noexcept
{
  if (query_id != _query_id) return;
  // Parked waiting on memory somebody else holds: same idle GPU as a downgrade,
  // arrived at differently.
  arm_prefetching();
}

void readahead_scan_manager::on_task_queue_empty(event::event_id_t, event::timestamp_t) noexcept
{
  // Nothing is waiting to be dispatched, so whatever the executor is doing it is
  // not about to read.  The strongest idle signal there is.
  arm_prefetching();
}

void readahead_scan_manager::start(prefetch_strategy strategy)
{
  // A backend that publishes a zero budget has opted out; running a worker that
  // can never issue anything would just be a thread parked on a condvar.
  if (_budget == 0) { return; }
  // Start-once.  A second call while the worker runs would move a fresh jthread
  // over the live one, and that move joins a worker whose stop token nothing
  // ever requests -- the worker watches @c _stop_source, not the jthread's own
  // source.  After @ref stop the gate is shut for good and the event subscriber
  // is torn down, so a second worker could only spin without issuing anything.
  if (is_running() || _stop_source.stop_requested()) { return; }
  _strategy = strategy;
  _prefetch_worker =
    std::jthread([this](const std::stop_token& st) { worker_loop(st); }, _stop_source.get_token());
  // Only now start draining the event-publisher mailbox: the hooks below arm
  // prefetching, and there must be a worker for them to arm.
  event::query_event_subscriber::start();

  // Eager does not wait to be invited: it reads ahead as far as the budget
  // allows from the moment there is anything to read.  Opportunistic stays
  // parked until one of the executor-idle signals below arms it.
  if (_strategy == prefetch_strategy::eager) { arm_prefetching(); }
}

void readahead_scan_manager::stop() noexcept
{
  // First, so no hook can be dispatched into this object -- or re-arm the
  // prefetching we are about to tear down -- while the rest of teardown runs.
  event::query_event_subscriber::stop();
  _stop_source.request_stop();
  // Cuts short the worker's wait for a ticket, which is otherwise the one place
  // teardown can sit for a full timeout -- and a ticket handed out now would
  // only buy a prefetch that is about to be abandoned.
  _gatekeeper.stop();
  if (_prefetch_worker.joinable()) { _prefetch_worker.join(); }
  // Nothing stages after the worker is gone.  Chunks still out stay where they
  // are and are charged to their HOST space like any others from here on.
  {
    std::lock_guard lock(_claims_mutex);
    _claims_draining = true;
    _claims.clear();
  }
  // Give in-flight prefetches a moment to return their tickets, so the summary
  // below describes a settled query.  Draining is about tickets coming back
  // rather than going out, so the stop above does not cut it short -- but it is
  // bounded anyway: an IO that never completes must not hold up teardown.
  //
  // Only worth waiting on if the gate was ever armed.  Unarmed it holds no
  // tickets to hand out and so has none outstanding, but it still reads as
  // undrained (nothing was ever handed out to come back), and waiting on that
  // would spend the full timeout for nothing.
  if (_prefetching_started.load(std::memory_order_relaxed)) {
    std::ignore = _gatekeeper.wait_for_all(std::chrono::milliseconds{200});
  }
  // One line per query, on the way down: the manager is per-query, so this is
  // the last moment its counters describe a whole query and nothing else.
  SIRIUS_LOG_INFO("[readahead] {}", summary());
}

std::string readahead_scan_manager::summary() const
{
  using kind         = prefetch_outcome_kind;
  auto const load    = [](auto const& c) { return c.load(std::memory_order_relaxed); };
  auto const outcome = [this](kind k) { return _counters.outcome(k); };

  auto const prefetched = outcome(kind::prefetched);
  auto const waited     = outcome(kind::wait_for_prefetch);
  auto const mem        = outcome(kind::skipped_memory_pressure);
  auto const behind     = outcome(kind::skipped_fell_behind);
  auto const nothing    = outcome(kind::nothing_to_issue);

  return std::format(
    "issued={}[prefetched={} wait_for_prefetch={}] "
    "skipped={}[memory_pressure={} fell_behind={} nothing_to_issue={}] "
    "candidates={}[dropped_expired={} dropped_fell_behind={}] "
    "operators_drained={} pacing[memory_retries={} idle_polls={} gate_timeouts={}] "
    "executor_reads={}[borrowed={}] staging[peak_bytes={} waits={} reserved_peak_bytes={}]",
    prefetched + waited,
    prefetched,
    waited,
    mem + behind + nothing,
    mem,
    behind,
    nothing,
    load(_counters.candidates_taken),
    load(_counters.dropped_expired),
    load(_counters.dropped_fell_behind),
    load(_counters.operators_drained),
    load(_counters.memory_retries),
    load(_counters.idle_polls),
    load(_counters.gate_timeouts),
    load(_counters.cold_read_tickets),
    load(_counters.borrowed),
    load(_counters.staged_bytes_peak),
    load(_counters.staging_waits),
    load(_counters.reserved_bytes_peak));
}

bool readahead_scan_manager::is_running() const noexcept
{
  // The worker itself, not the budget: the budget is settled at construction
  // now, so it says only that a worker COULD run, not that one does.
  return _prefetch_worker.joinable() && !_stop_source.stop_requested();
}

void readahead_scan_manager::register_scan_task(std::shared_ptr<op::scan::scan_info> const& task,
                                                std::size_t operator_id)
{
  if (!task) { return; }
  auto op_index        = _operator_id_to_queue_index.at(operator_id);
  auto& prefetch_queue = _ordered_work_queues.at(op_index);
  prefetch_queue->push(task);
  if (_physical_counters && _physical_counters->track_units) {
    try {
      if (auto const* parquet = dynamic_cast<op::scan::parquet_split_info const*>(task.get())) {
        std::vector<std::string_view> seen;
        for (auto const& slice : parquet->rg_slices) {
          if (std::ranges::find(seen, slice.file_path) != seen.end()) continue;
          seen.emplace_back(slice.file_path);
          _physical_counters->readahead_registration(_query_token, slice.file_path);
        }
      }
    } catch (...) {  // Test observation must not affect a published split.
    }
  }
}

void readahead_scan_manager::mark_operator_closed(std::size_t operator_id)
{
  auto op_index        = _operator_id_to_queue_index.at(operator_id);
  auto& prefetch_queue = _ordered_work_queues.at(op_index);
  prefetch_queue->close();
}

void readahead_scan_manager::update_scan_state(std::size_t,
                                               const op::scan::scan_info* task,
                                               cucascade::io::cache::scan_stage stage)
{
  // A zero budget means the backend opted out, so there is no readahead for this
  // read to compete with and no budget to charge it against.
  if (task == nullptr || _budget == 0) { return; }
  if (stage != cucascade::io::cache::scan_stage::reading &&
      stage != cucascade::io::cache::scan_stage::disposed)
    return;
  auto key = task->weak_from_this();
  std::lock_guard lock(_tickets_mutex);
  auto it = _tickets.find(key);

  if (stage == cucascade::io::cache::scan_stage::reading) {
    // Stage publication precedes this call. Do not recreate an entry if a
    // disposal overtook this report while it was waiting for the mutex.
    if (task->get_scan_stage() == cucascade::io::cache::scan_stage::disposed) return;
    if (it != _tickets.end()) {
      it->second->demand_started = true;
      return;
    }
    auto ticket            = std::make_shared<scan_ticket>();
    ticket->owner          = scan_ticket::phase::demand;
    ticket->demand_started = true;
    // Demand acquisition never waits for budget capacity. Serialize it with
    // ownership publication so prefetch cannot install a second charge.
    if (_shared_budget) ticket->shared = acquire_shared_ticket(*task, true);
    _tickets.emplace(key, std::move(ticket));
    _counters.cold_read_tickets.fetch_add(1, std::memory_order_relaxed);
    if (_gatekeeper.acquire_or_borrow()) {
      _counters.borrowed.fetch_add(1, std::memory_order_relaxed);
    }
    return;
  }

  // The scan is done with the split, so its staging chunks are the cache's to
  // reclaim: the memory bound has that room again.
  refund_staging_locked(key);

  if (it != _tickets.end()) {
    // An in-flight prefetch still owns both credits until its completion, even
    // if its consumer is disposed or the manager is destroyed in the meantime.
    if (it->second->owner == scan_ticket::phase::demand) {
      it->second->shared.reset();
      _gatekeeper.release();
    }
    _tickets.erase(it);
  }
}

readahead_scan_manager::staging_charge readahead_scan_manager::charge_staging(
  std::shared_ptr<op::scan::scan_info> const& task)
{
  auto const bytes = task->prefetch_staging_bytes();
  // Nothing to stage: no cache, or no ranges.  It holds no memory, so it must
  // not take up room in a bound counted in splits either.
  if (bytes == 0) { return staging_charge::charged; }

  split_key key = task;
  std::lock_guard lock(_tickets_mutex);
  // The stage is published before the disposal report, and that report refunds
  // under this mutex: a split still live here is refunded after this charge,
  // and one already disposed must not be charged at all.
  if (task->get_scan_stage() == cucascade::io::cache::scan_stage::disposed) {
    return staging_charge::disposed;
  }
  if (_staged.contains(key)) { return staging_charge::charged; }

  // One split always fits: a bound smaller than a single split would otherwise
  // turn the readahead off for good.
  auto const fits = [&] {
    if (_staged.empty()) { return true; }
    if (_memory_bound.bytes.has_value()) {
      return _staged_bytes <= *_memory_bound.bytes && bytes <= *_memory_bound.bytes - _staged_bytes;
    }
    return _memory_bound.scans == 0 || _staged.size() < _memory_bound.scans;
  };
  if (!fits()) {
    // A split that went away without a disposal report (its report threw, say)
    // would otherwise hold its charge, and the readahead back, for the rest of
    // the query.  Its chunks went with its handles, so the charge is stale.
    for (auto it = _staged.begin(); it != _staged.end();) {
      auto const stale = it++;
      if (stale->first.expired()) { refund_staging_locked(stale->first); }
    }
    if (!fits()) { return staging_charge::over_budget; }
  }
  staged_split staged{.bytes = bytes, .claims = {}};
  if (_memory_bound.reserve) {
    auto const device = task->prefetch_device().value_or(-1);
    task->for_each_staging_part([&](cucascade::io::cache::fs_cache const& cache, std::size_t part) {
      staged.claims.emplace_back(claim_key{&cache, device}, part);
    });
    // Everything that can throw comes first, so a failure charges nothing.
    std::lock_guard claims_lock(_claims_mutex);
    if (!_claims_draining) {
      for (auto const& [claim, part] : staged.claims) {
        auto [it, inserted] = _claims.try_emplace(claim);
        if (inserted) { it->second.lease = claim.cache->lease_staging(task->prefetch_device()); }
      }
      auto node = _staged.emplace(std::move(key), std::move(staged));
      for (auto const& [claim, part] : node.first->second.claims) {
        _claims.find(claim)->second.charged += part;
      }
    } else {
      staged.claims.clear();
      _staged.emplace(std::move(key), std::move(staged));
    }
  } else {
    _staged.emplace(std::move(key), std::move(staged));
  }
  _staged_bytes += bytes;
  // Only written under the mutex, so a plain store keeps it monotone.
  if (_staged_bytes > _counters.staged_bytes_peak.load(std::memory_order_relaxed)) {
    _counters.staged_bytes_peak.store(_staged_bytes, std::memory_order_relaxed);
  }
  return staging_charge::charged;
}

void readahead_scan_manager::refund_staging(split_key const& split)
{
  std::lock_guard lock(_tickets_mutex);
  refund_staging_locked(split);
}

void readahead_scan_manager::refund_staging_locked(split_key const& split)
{
  auto const it = _staged.find(split);
  if (it == _staged.end()) { return; }
  _staged_bytes -= it->second.bytes;
  if (!it->second.claims.empty()) {
    std::lock_guard lock(_claims_mutex);
    for (auto const& [claim, part] : it->second.claims) {
      // Gone once stop() has released the claims.
      if (auto const found = _claims.find(claim); found != _claims.end()) {
        found->second.charged -= std::min(part, found->second.charged);
      }
    }
    // While the worker reads ahead the room is kept for the next split.
    if (_claims_draining) { shrink_claims_locked(); }
  }
  _staged.erase(it);
}

void readahead_scan_manager::grow_claims()
{
  std::lock_guard lock(_claims_mutex);
  if (_claims_draining) { return; }
  auto const claimed = [this] {
    std::size_t total = 0;
    for (auto const& entry : _claims) {
      total += entry.second.lease.bytes();
    }
    return total;
  };
  for (auto& [key, claim] : _claims) {
    // A byte bound is claimed whole the first time the query stages anywhere:
    // later, HOST may have filled up with spills.
    if (std::exchange(claim.fresh, false) && _memory_bound.bytes.has_value()) {
      auto const total = claimed();
      if (*_memory_bound.bytes > total) { claim.lease.grow_by(*_memory_bound.bytes - total); }
    }
    if (claim.charged <= claim.lease.bytes()) { continue; }
    auto const deficit = claim.charged - claim.lease.bytes();
    // Under a byte bound the claims add up to the bound: room another claim is
    // not using moves here rather than being claimed on top.
    if (_memory_bound.bytes.has_value()) {
      auto const total    = claimed();
      auto const headroom = *_memory_bound.bytes > total ? *_memory_bound.bytes - total : 0;
      auto missing        = deficit > headroom ? deficit - headroom : 0;
      for (auto& [other_key, other] : _claims) {
        if (missing == 0) { break; }
        if (&other == &claim || other.lease.bytes() <= other.charged) { continue; }
        auto const before = other.lease.bytes();
        auto const spare  = before - other.charged;
        other.lease.shrink_to(before - std::min(spare, missing));
        missing -= std::min(missing, before - other.lease.bytes());
      }
    }
    // A space that cannot cover it grants what it has; the split's chunks past
    // the claim are then allocated like any others, and may be refused.
    claim.lease.grow_by(deficit);
  }
  auto const total = claimed();
  if (total > _counters.reserved_bytes_peak.load(std::memory_order_relaxed)) {
    _counters.reserved_bytes_peak.store(total, std::memory_order_relaxed);
  }
}

void readahead_scan_manager::shrink_claims_locked() noexcept
{
  for (auto& entry : _claims) {
    entry.second.lease.shrink_to(entry.second.charged);
  }
}

prefetch_outcome_kind readahead_scan_manager::classify_prefetch(
  bool allocation_failed,
  bool split_alive,
  bool issued_io,
  cucascade::io::cache::scan_stage stage) noexcept
{
  // A hard failure outranks anything the consumer was doing: with no buffers
  // there was never an attempt to be early or late for.
  if (allocation_failed) { return prefetch_outcome_kind::skipped_memory_pressure; }
  // The split is gone, so whatever it was going to be read for already happened.
  if (!split_alive) { return prefetch_outcome_kind::skipped_fell_behind; }
  if (!issued_io) {
    return stage >= cucascade::io::cache::scan_stage::preparing
             ? prefetch_outcome_kind::skipped_fell_behind
             : prefetch_outcome_kind::nothing_to_issue;
  }
  // IO landed.  `reading` is carved out of "preparing or higher" because it is
  // the more specific case: the consumer is on this split right now and is
  // waiting on the very prefetch that just settled.
  if (stage == cucascade::io::cache::scan_stage::reading) {
    return prefetch_outcome_kind::wait_for_prefetch;
  }
  if (stage >= cucascade::io::cache::scan_stage::preparing) {
    return prefetch_outcome_kind::skipped_fell_behind;
  }
  return prefetch_outcome_kind::prefetched;
}

readahead_scan_manager::prefetch_candidate readahead_scan_manager::get_next_prefetching_candidate()
{
  // Never blocks.  There is nothing to wait on here that the worker cannot wait
  // on better: it holds a ticket while it is in here, and an empty queue is a
  // reason to give that ticket back, not to sit on it.
  while (!_stop_source.stop_requested()) {
    auto const index = _cursor.load(std::memory_order_relaxed);
    // Every operator has drained.  The queues are in execution order, so there
    // is nothing behind the cursor to go back for.
    if (index >= _ordered_work_queues.size()) { return {}; }

    auto& prefetch_queue = _ordered_work_queues.at(index);
    auto next            = prefetch_queue->get_next_candidate(_counters);
    if (!next.has_value()) { return {}; }  // empty, but this operator is still open
    if (*next) { return {std::move(*next), prefetch_queue->operator_id}; }

    // Finished: drained AND closed, so move past it for good and try the next
    // operator straight away -- it may have splits queued already.
    _counters.operators_drained.fetch_add(1, std::memory_order_relaxed);
    _cursor.fetch_add(1, std::memory_order_relaxed);
  }
  return {};
}

void readahead_scan_manager::settle_prefetch(split_key const& split,
                                             std::shared_ptr<scan_ticket> const& ticket,
                                             bool covered)
{
  std::lock_guard lock(_tickets_mutex);
  auto it             = _tickets.find(split);
  auto task           = split.lock();
  bool const retained = it != _tickets.end() && it->second == ticket && task &&
                        task->get_scan_stage() != cucascade::io::cache::scan_stage::disposed;
  if (retained && !covered && ticket->demand_started) {
    // Failure or partial coverage leaves demand IO outstanding. Transfer the
    // existing charge; disposal will release it, without a gap or double count.
    ticket->owner = scan_ticket::phase::demand;
    return;
  }
  ticket->shared.reset();
  _gatekeeper.release();
  if (retained && covered) {
    ticket->owner = scan_ticket::phase::covered;
  } else if (it != _tickets.end() && it->second == ticket) {
    _tickets.erase(it);
  }
}

void readahead_scan_manager::on_prefetch_complete(split_key const& split,
                                                  std::shared_ptr<scan_ticket> const& ticket,
                                                  op::scan::scan_info::prefetch_outcome out)
{
  auto const task = split.lock();
  // Only complete, successful coverage eliminates future demand IO. Merely
  // issuing one datasource says nothing about the rest of this split.
  settle_prefetch(split, ticket, out.ok && out.covered && out.declined == 0);
  _counters.record(
    classify_prefetch(out.declined_memory_pressure > 0,
                      task != nullptr,
                      out.issued > 0,
                      task ? task->get_scan_stage() : cucascade::io::cache::scan_stage::disposed));
}

void readahead_scan_manager::worker_loop(const std::stop_token& st)
{
  // Bounds how long a stop can go unnoticed if it races the wait; a stop that
  // lands while parked here wakes the gate directly.
  constexpr auto k_slot_wait = std::chrono::milliseconds{100};
  // Back-off when the order has nothing to prefetch right now.
  constexpr auto k_idle_wait = std::chrono::milliseconds{10};

  enum class issue_result { issued, finished, memory_pressure };
  // Whether any request of the split the worker last attempted owns staging
  // buffers, which decides whether its memory charge stays.  Reset per attempt.
  bool staged = false;
  auto try_issue =
    [&](prefetch_candidate const& candidate, bool delayed_retry, bool& slot_transferred) {
      if (candidate.task->has_fallen_behind()) {
        _counters.record(prefetch_outcome_kind::skipped_fell_behind);
        return issue_result::finished;
      }
      std::shared_ptr<scan_ticket> ticket;
      split_key split = candidate.task;
      try {
        ticket = std::make_shared<scan_ticket>();
        if (_shared_budget) {
          ticket->shared = acquire_shared_ticket(*candidate.task, false);
          if (!ticket->shared) {
            _counters.record(prefetch_outcome_kind::skipped_memory_pressure);
            return issue_result::finished;
          }
        }
        // The shared-budget wait above must not hold the bookkeeping mutex:
        // demand can win while we wait, and must never wait for speculative IO.
        std::lock_guard lock(_tickets_mutex);
        if (candidate.task->has_fallen_behind() || !_tickets.emplace(split, ticket).second) {
          _counters.record(prefetch_outcome_kind::skipped_fell_behind);
          return issue_result::finished;
        }
        slot_transferred = true;
      } catch (...) {
        _counters.record(prefetch_outcome_kind::skipped_memory_pressure);
        return issue_result::finished;
      }
      auto attempt = [&] {
        bool evict_on_failure = delayed_retry;
        while (!st.stop_requested()) {
          if (candidate.task->has_fallen_behind()) {
            _counters.record(prefetch_outcome_kind::skipped_fell_behind);
            return issue_result::finished;
          }

          if (evict_on_failure) _counters.memory_retries.fetch_add(1, std::memory_order_relaxed);
          op::scan::scan_info::prepare_outcome prep;
          // This runs on a jthread, so an escaping exception is std::terminate for
          // the whole process -- far too much for a best-effort prefetcher.  Both
          // calls allocate (the fan-in completion here, the evictor's latch inside
          // prepare), so bad_alloc is reachable exactly when the readahead is
          // earning its keep.  A throw is treated as "not issued": prefetch can only
          // throw before its prefetch_completion exists, because everything from
          // there on is noexcept and the report is what hands the slot over, so the
          // accounting is settled below on every non-issued path.
          try {
            prep = candidate.task->prepare_for_prefetching(evict_on_failure);
            if (prep.prepared > 0) { staged = true; }
            if (prep.ready()) {
              candidate.task->prefetch([ticket, weak = weak_from_this(), split](
                                         op::scan::scan_info::prefetch_outcome out) noexcept {
                // weak, not shared: a completion firing after the query tore the
                // manager down must not resurrect it.
                if (auto self = weak.lock()) { self->on_prefetch_complete(split, ticket, out); }
              });
              return issue_result::issued;
            }
          } catch (std::exception const& e) {
            SIRIUS_LOG_WARN("[readahead] prefetch attempt abandoned: {}", e.what());
            _counters.record(prefetch_outcome_kind::skipped_memory_pressure);
            return issue_result::finished;
          } catch (...) {
            SIRIUS_LOG_WARN("[readahead] prefetch attempt abandoned: unknown exception");
            _counters.record(prefetch_outcome_kind::skipped_memory_pressure);
            return issue_result::finished;
          }
          if (prep.fell_behind > 0 || candidate.task->has_fallen_behind()) {
            _counters.record(prefetch_outcome_kind::skipped_fell_behind);
            return issue_result::finished;
          }
          // Nothing was refused for want of memory, so there is nothing to wait for:
          // this split has no request to prepare at all.
          if (prep.failed == 0) {
            _counters.record(prefetch_outcome_kind::nothing_to_issue);
            return issue_result::finished;
          }
          // First retry with synchronous eviction. A further attempt must yield
          // capacity and back off, and is allowed only once by the outer loop.
          if (evict_on_failure) return issue_result::memory_pressure;
          evict_on_failure = true;
        }
        // Stopped mid-preparation: the pool never satisfied it.
        _counters.record(prefetch_outcome_kind::skipped_memory_pressure);
        return issue_result::finished;
      };
      auto result = attempt();
      if (result != issue_result::issued) settle_prefetch(split, ticket, false);
      return result;
    };

  prefetch_candidate retry;
  // A split already taken off its queue that the memory bound has no room for
  // yet.  It keeps its place: the worker asks again for it, not for the next
  // split, so the bound never reorders the readahead.
  prefetch_candidate parked;
  while (!st.stop_requested()) {
    // Every operator drained: nothing will ever be worth prefetching again.
    if (!retry && !parked &&
        _cursor.load(std::memory_order_relaxed) >= _ordered_work_queues.size()) {
      break;
    }

    // One slot per in-flight prefetch.  Past this point the slot is held and has
    // to be released exactly once: by the completion when the IO was issued, or
    // by one of the give-up paths below.
    if (!_gatekeeper.acquire_for(k_slot_wait)) {
      _counters.gate_timeouts.fetch_add(1, std::memory_order_relaxed);
      continue;
    }
    if (st.stop_requested()) {
      _gatekeeper.release();
      break;
    }

    bool const delayed_retry = bool(retry);
    bool const was_parked    = !delayed_retry && bool(parked);
    auto candidate           = delayed_retry ? std::exchange(retry, {})
                               : was_parked  ? std::exchange(parked, {})
                                             : get_next_prefetching_candidate();
    if (!candidate) {
      // Nothing to read ahead of yet.  Hand the slot straight back rather than
      // sit on it -- budget held by an idle worker is budget the rest of the
      // order cannot use.
      _counters.idle_polls.fetch_add(1, std::memory_order_relaxed);
      _gatekeeper.release();
      std::this_thread::sleep_for(k_idle_wait);
      continue;
    }

    if (!delayed_retry && !was_parked) {
      _counters.candidates_taken.fetch_add(1, std::memory_order_relaxed);
    }

    // Charge the split's staging chunks before attaching them.  A delayed retry
    // kept its charge through the back-off.
    if (!delayed_retry) {
      std::optional<staging_charge> charge;
      try {
        charge = charge_staging(candidate.task);
      } catch (...) {  // NOLINT(bugprone-empty-catch)
        // bad_alloc recording the charge: reported below as memory pressure.
      }
      if (!charge || *charge == staging_charge::disposed ||
          (*charge == staging_charge::over_budget && candidate.task->has_fallen_behind())) {
        // Nothing was charged.  The consumer got to a split it was held back
        // for, or was already done with it; a failed charge is the pool's doing.
        _counters.record(charge ? prefetch_outcome_kind::skipped_fell_behind
                                : prefetch_outcome_kind::skipped_memory_pressure);
        _gatekeeper.release();
        continue;
      }
      if (*charge == staging_charge::over_budget) {
        // No IO capacity is held while waiting for a disposal to make room;
        // like idle polling, stop latency is bounded by the wait.
        if (!was_parked) { _counters.staging_waits.fetch_add(1, std::memory_order_relaxed); }
        parked = std::move(candidate);
        _gatekeeper.release();
        std::this_thread::sleep_for(k_idle_wait);
        continue;
      }
    }

    bool slot_transferred = false;
    // Claim what the charge above added before attaching the buffers that use it.
    if (!delayed_retry && _memory_bound.reserve) {
      try {
        grow_claims();
      } catch (...) {  // NOLINT(bugprone-empty-catch)
        // The split is staged outside the claim, like one a full space cut short.
      }
    }

    staged            = false;
    auto const result = try_issue(candidate, delayed_retry, slot_transferred);
    if (result == issue_result::issued) continue;
    if (!slot_transferred) _gatekeeper.release();
    // An attempt that attached no buffer holds no cache memory.  One that did
    // (a split spanning files can be staged in part) keeps its charge until the
    // split is disposed, and so does one about to be retried.
    if (!staged && !(result == issue_result::memory_pressure && !delayed_retry)) {
      refund_staging(candidate.task);
    }
    if (result == issue_result::memory_pressure) {
      if (delayed_retry) {
        _counters.record(prefetch_outcome_kind::skipped_memory_pressure);
      } else {
        retry = std::move(candidate);
        // No IO capacity is held during backoff. Like idle polling, stop latency
        // is bounded by 10 ms; cancellation is checked before acquiring again.
        std::this_thread::sleep_for(k_idle_wait);
      }
    }
  }
  if (retry) _counters.record(prefetch_outcome_kind::skipped_memory_pressure);
  // Stopped while held back by the memory bound: taken, never staged.
  if (parked) _counters.record(prefetch_outcome_kind::skipped_memory_pressure);
  // Nothing more will be read ahead: give back the room no staged split is
  // using now, and the rest as those splits are disposed.
  {
    std::lock_guard lock(_claims_mutex);
    _claims_draining = true;
    shrink_claims_locked();
  }
}

shared_scan_budget::token readahead_scan_manager::acquire_shared_ticket(
  const op::scan::scan_info& task, bool demand)
{
  std::vector<shared_scan_budget::request> requests;
  for (auto const& source : task.datasources()) {
    auto backend = source->io_ctx();
    if (!backend || !backend->can_use_fs_cache()) continue;
    auto limit = _budget_override.value_or(backend->n_max_concurrent_scans());
    if (!limit) {
      if (!demand) return {};
      continue;
    }
    requests.push_back({reinterpret_cast<std::uintptr_t>(backend.get()), limit});
  }
  return _shared_budget->acquire(std::move(requests), _query_id, _stop_source.get_token(), demand);
}

void readahead_scan_manager::arm_prefetching()
{
  // Once: reload() adds the budget to the count, so a second arming would
  // double it.  Adding rather than assigning is what keeps the tickets the
  // executor borrowed before this point on the books -- those reads are still
  // in flight and will return them, so the readahead must not be handed a full
  // allowance on top.
  //
  // This is also the only arming there is -- the gatekeeper starts with no
  // tickets, so the worker's acquire simply times out until this runs.
  if (_prefetching_started.exchange(true)) { return; }
  _gatekeeper.reload();
}

}  // namespace sirius::scan_manager
