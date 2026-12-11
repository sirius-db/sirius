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

#pragma once

#include "event/query_event_subscriber.hpp"
#include "op/scan/gpu_ingestible_types.hpp"
#include "planner/query_index.hpp"
#include "scan_manager/config.hpp"
#include "scan_manager/gatekeeper.hpp"
#include "scan_manager/shared_scan_budget.hpp"

#include <cucascade/io/cache/fs_cache.hpp>
#include <cucascade/io/cache/types.hpp>

#include <array>
#include <atomic>
#include <chrono>
#include <compare>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sirius::op::scan {
class scan_info;
struct physical_check_counters;
}  // namespace sirius::op::scan

namespace sirius::planner {
class query;
}  // namespace sirius::planner

namespace sirius::scan_manager {

/// How one prefetch attempt turned out, judged when it COMPLETES against what
/// the consumer was doing at that instant -- not when it was issued.  Issue time
/// says only what the readahead intended; completion time says whether it
/// actually got there first, which is the whole question.
///
/// Exactly one applies per attempt, in this priority order.  The first two rules
/// overlap on @c reading -- a consumer that is reading is also "preparing or
/// higher" -- and @ref wait_for_prefetch wins, because it is the more specific
/// statement: the prefetch did land, the consumer was simply already on it.
enum class prefetch_outcome_kind : std::uint8_t {
  /// The pool could not attach staging buffers, so nothing was ever claimable.
  skipped_memory_pressure,
  /// The split is gone (its weak_ptr expired) or the consumer had reached
  /// @c preparing or beyond by the time the prefetch settled: the readahead was
  /// working behind the executor rather than in front of it.
  skipped_fell_behind,
  /// IO went out and had not finished by the time the consumer started reading,
  /// so the read is waiting on a prefetch that is on the right split but late.
  wait_for_prefetch,
  /// IO went out and completed while the consumer had still not reached this
  /// split -- the readahead got there first, which is the point of it.
  prefetched,
  /// The attempt had nothing to issue: a split with no ranges, or a scan with no
  /// prefetching cache to issue into (@c cache.mode: os, whose readahead has no
  /// pinned cache to fill).  Neither a win nor a miss.
  nothing_to_issue,

  /// Not an outcome -- the enumerator count, so the counters can be an array
  /// indexed by kind.  Keep it last, and add new kinds above it: a new kind then
  /// gets its counter for free instead of needing a matching case somewhere else.
  klast,
};

/// What one query's readahead did: every outcome, plus where the worker's time
/// went and how much the executor competed with it.
///
/// The counters live on the per-query manager, so they need no epoch or
/// delta bookkeeping to be read.
struct readahead_counters {
  // ---- outcomes: exactly one per attempt that reached a decision ------------
  /// One counter per @ref prefetch_outcome_kind, indexed by the enum itself.
  std::array<std::atomic<std::uint64_t>, static_cast<std::size_t>(prefetch_outcome_kind::klast)>
    outcomes{};

  void record(prefetch_outcome_kind kind) noexcept
  {
    outcomes[static_cast<std::size_t>(kind)].fetch_add(1, std::memory_order_relaxed);
  }

  [[nodiscard]] std::uint64_t outcome(prefetch_outcome_kind kind) const noexcept
  {
    return outcomes[static_cast<std::size_t>(kind)].load(std::memory_order_relaxed);
  }

  // ---- candidate selection -------------------------------------------------
  /// Splits handed to the worker.  The denominator the outcomes above divide.
  std::atomic<std::uint64_t> candidates_taken{0};
  /// Dropped at the head of a queue because the split was already gone.
  std::atomic<std::uint64_t> dropped_expired{0};
  /// Dropped at the head of a queue because the consumer had reached it first --
  /// the readahead never even got to attempt these, which is why they are
  /// counted apart from @ref skipped_fell_behind.
  std::atomic<std::uint64_t> dropped_fell_behind{0};
  /// Operators retired: drained and closed, so the cursor moved past them.
  std::atomic<std::uint64_t> operators_drained{0};

  // ---- pacing: where the worker's time went --------------------------------
  /// Preparations retried after the pool had nothing to give.
  std::atomic<std::uint64_t> memory_retries{0};
  /// Took a slot and found no candidate to spend it on.
  std::atomic<std::uint64_t> idle_polls{0};
  /// Could not even take a slot: every one was already in flight.
  std::atomic<std::uint64_t> gate_timeouts{0};

  // ---- memory bound ----------------------------------------------------------
  /// Splits the worker held back because staging them would have exceeded the
  /// readahead's memory bound.  Counted once per split, not once per poll.
  std::atomic<std::uint64_t> staging_waits{0};
  /// The most pinned cache memory this query's read-ahead splits held at once.
  std::atomic<std::uint64_t> staged_bytes_peak{0};
  /// The most HOST memory this query's readahead had claimed for staging at once.
  std::atomic<std::uint64_t> reserved_bytes_peak{0};

  // ---- competition from the executor ---------------------------------------
  /// Reads the readahead never covered, which therefore spent a ticket of its
  /// budget on their own IO.
  std::atomic<std::uint64_t> cold_read_tickets{0};
  /// Of those, the ones the budget could not cover, so the readahead was left
  /// over-subscribed until the ticket came back.  A quiet readahead with a high
  /// count here was crowded out; one with a low count simply had nothing to do.
  std::atomic<std::uint64_t> borrowed{0};
};

/// Per-query readahead for GPU scans.
///
/// One work queue per scan operator, held in execution order and fed by the
/// coalescer as it emits splits.  A single worker walks them with a cursor that
/// only moves forward -- an operator is left behind once its producer has closed
/// and its queue is drained -- spending a @ref gatekeeper ticket on each prefetch
/// it issues and getting it back when that IO settles.
///
/// Held by @c shared_ptr (splits report into it from their own threads) and
/// inherits @c enable_shared_from_this so an in-flight prefetch completion can
/// find the manager again without keeping it alive.
///
/// NUMA placement: the worker never builds host reads itself; it drives each
/// split's datasources through the cache's prefetch.  Each prefetch request
/// carries the split's GPU (the scan input fadvises with its preferred device),
/// and the cache resolves that GPU to its NUMA node through the topology index
/// Sirius builds it with.  The request's staging chunks are allocated on that
/// node, and every readahead host read reaches the reactors with it in
/// @c io_req_hint::preferred_numa (at @c io_priority::low), so the backend
/// prefers a reactor local to the split's GPU whichever CPU this worker runs on.
/// See test_readahead_tickets.cpp "readahead prefetch reads carry a NUMA hint".
///
/// Memory bound: a ticket only limits IO in flight -- it comes back when the
/// prefetch settles, while the split's staging chunks stay pinned until its scan
/// is done with them.  So the worker also charges each split's staging bytes
/// (@c scan_info::prefetch_staging_bytes) before attaching its buffers and
/// refunds them when the split is disposed, and holds a split back while the
/// charge would not fit.  The bound is @c max_readahead_bytes when configured,
/// otherwise a split count derived from the scan budget
/// (@c scan_manager_config::resolve_readahead_memory).  With
/// @c cache.eviction: @c idle the readahead is the only thing that attaches
/// staging buffers (see @c scan_manager_config::defers_prefetch_staging), so
/// this is then the bound on the cache memory a query's scans hold.
///
/// Reservation: when the bound says so (@c readahead_memory_bound::reserve),
/// the manager also claims that memory from the HOST space through the cache's
/// staging leases, one per cache and device it stages for, so that spills
/// filling the space cannot take it.  A byte bound is claimed whole at the first
/// split; a split-count bound is claimed split by split as charges grow, and
/// kept.  Once the worker has no operator left to read ahead for, each disposal
/// shrinks the claims to what is still charged, and @ref stop gives back the rest.
class readahead_scan_manager : public std::enable_shared_from_this<readahead_scan_manager>,
                               public event::query_event_subscriber {
 public:
  /// Registers for @p publisher's events; the mailbox is only drained once
  /// @ref start runs.
  ///
  /// @p budget is the serving backend's @c ioctx::n_max_concurrent_scans -- the
  /// number of scan IOs worth keeping in flight, which the gatekeeper rations
  /// between the readahead and the executor.  Zero means the backend opts out,
  /// and @ref start is then a no-op: there is no point running a worker that may
  /// never issue anything.
  ///
  /// @p memory_bound bounds the pinned cache memory the splits this readahead
  /// staged may hold at once (see @c scan_manager_config::resolve_readahead_memory);
  /// the default is no bound.
  readahead_scan_manager(event::query_event_publisher& publisher,
                         std::size_t budget,
                         std::shared_ptr<shared_scan_budget> shared_budget = nullptr,
                         std::optional<std::size_t> budget_override        = std::nullopt,
                         std::shared_ptr<op::scan::physical_check_counters> physical_counters = {},
                         readahead_memory_bound memory_bound                                  = {})
    : event::query_event_subscriber(publisher,
                                    {event::event_type::task_deployed,
                                     event::event_type::task_queue_empty,
                                     event::event_type::memory_downgrade_for_task,
                                     event::event_type::wait_for_memory_for_task}),
      _budget(budget),
      _gatekeeper(static_cast<int>(budget)),
      _physical_counters(std::move(physical_counters)),
      _shared_budget(std::move(shared_budget)),
      _budget_override(budget_override),
      _memory_bound(memory_bound)
  {
  }
  /// Stops and joins both workers -- the prefetch worker and the event subscriber.
  ~readahead_scan_manager() override;
  readahead_scan_manager(readahead_scan_manager const&)            = delete;
  readahead_scan_manager& operator=(readahead_scan_manager const&) = delete;

  [[nodiscard]] std::string_view name() const noexcept override { return "readahead"; }

  /// Seed the per-operator readahead order for @p query once, before start() or
  /// publishing splits. The query ID and order are immutable once workers start.
  void prepare_for_query(const sirius::planner::query& query);

  /// Start the worker that drives the readahead.  Idempotent: a second call
  /// while the worker is running does nothing.  A no-op once @ref stop has run
  /// --- the readahead's lifecycle is start-once, stop-once, so once torn down
  /// it stays that way --- and a no-op when the budget this was built with is
  /// zero.
  void start(prefetch_strategy strategy = prefetch_strategy::eager);

  /// A task reached an executor.  Under @c prefetch_strategy::opportunistic a
  /// deployment that is NOT a scan is the signal to issue one prefetch: a
  /// pipeline thread just went to compute rather than to read, so the device
  /// has capacity the executor is not about to use.  Ignored under
  /// @c eager, which does not wait to be told.
  void on_task_deployed(event::event_id_t,
                        event::timestamp_t,
                        query_id_t query_id,
                        std::size_t operator_id,
                        op::SiriusPhysicalOperatorType operator_type,
                        int gpu_id) noexcept override;

  /// The scheduler's queue ran dry.  Nothing is waiting to be dispatched, so
  /// whatever the executor is doing it is not about to read -- the strongest
  /// idle signal available, and under @c opportunistic the moment to fill the
  /// budget rather than trickle.  Ignored under @c eager.
  void on_task_queue_empty(event::event_id_t, event::timestamp_t) noexcept override;

  /// An executor is spilling to make room for a task.  The GPU does no work for
  /// the duration, so under @c opportunistic this both refills the credits and
  /// lifts the restriction that read-ahead stay within the current group: with
  /// the executor stalled there is no order left to stay in step with, and the
  /// far more useful thing is to be further ahead when it resumes.  Ignored
  /// under @c eager, which is already reading as far ahead as its budget allows.
  void on_memory_downgrade_for_task(event::event_id_t,
                                    event::timestamp_t,
                                    query_id_t query_id,
                                    std::size_t operator_id,
                                    int gpu_id,
                                    std::size_t shortfall_bytes) noexcept override;

  /// An executor is about to block waiting for memory to free up.  Same shape
  /// of opportunity as @ref on_memory_downgrade_for_task and handled the same
  /// way: the task is parked and the GPU is about to be idle, so the device's
  /// IO path is free and read-ahead costs the executor nothing it wanted.
  /// Ignored under @c eager, which is already reading as far ahead as it can.
  void on_wait_for_memory_for_task(event::event_id_t,
                                   event::timestamp_t,
                                   query_id_t query_id,
                                   std::size_t operator_id,
                                   int gpu_id,
                                   std::size_t bytes_needed) noexcept override;

  /// Report that @p task, emitted under @p operator_id, reached @p stage.
  /// The split is owned by shared_ptr, as in register_scan_task. Its stage must
  /// be published via set_scan_stage before this notification. Wakes the worker
  /// so a freed slot is refilled.
  void update_scan_state(std::size_t operator_id,
                         const op::scan::scan_info* task,
                         cucascade::io::cache::scan_stage stage);

  /// Report that @p operator_id's producer has finished: every split it will
  /// ever emit has been registered.  Until this arrives the operator cannot be
  /// retired, because "all splits registered so far are done" is indistinguishable
  /// from "the next split has not been emitted yet" — and retirement is one-way,
  /// so guessing wrong permanently drops the operator out of the prefetch order.
  ///
  /// Called from every close path of the producer, including failures: a slot
  /// that closed with an exception emits nothing further either.
  void mark_operator_closed(std::size_t operator_id);

  [[nodiscard]] bool is_running() const noexcept;

  /// Record a split under the operator that produced it.  Splits are kept in
  /// emission order, which is the order the worker prefetches them in.
  void register_scan_task(std::shared_ptr<op::scan::scan_info> const& task,
                          std::size_t operator_id);

  /// Request the worker to stop and join it.  Terminal: subsequent @ref start
  /// calls are no-ops.  Safe to call when not started, and safe to call twice.
  void stop() noexcept;

  /// The rule behind @ref prefetch_outcome_kind, a pure function so it can be
  /// read -- and tested -- without a live manager.  @p stage is the consumer's
  /// stage at completion; @p split_alive is false once the split's weak_ptr has
  /// expired.
  [[nodiscard]] static prefetch_outcome_kind classify_prefetch(
    bool allocation_failed,
    bool split_alive,
    bool issued_io,
    cucascade::io::cache::scan_stage stage) noexcept;

  /// This query's readahead outcomes.  Exposed for tests and diagnostics; the
  /// log line built from them is @ref summary.
  [[nodiscard]] readahead_counters const& counters() const noexcept { return _counters; }

  /// One-line account of this query's readahead, in the shape
  /// @c fs_cache::summary uses.  Safe to call at any time; the
  /// counters are relaxed atomics and a concurrent update only means the line
  /// is a moment stale.
  [[nodiscard]] std::string summary() const;

 private:
  /// One split picked for prefetching, with the operator it was emitted under.
  /// The completion needs both, and only the queue it came from knows the
  /// second, so they travel together rather than being looked up again later.
  struct prefetch_candidate {
    std::shared_ptr<op::scan::scan_info> task;
    std::size_t operator_id{0};

    explicit operator bool() const noexcept { return task != nullptr; }
  };

  prefetch_candidate get_next_prefetching_candidate();

  /// Both budgets have one owner per split. A prefetch publishes this before
  /// preparing/issuing IO; demand joins it rather than charging another ticket.
  /// A covered entry holds no capacity, but remembers success until disposal.
  struct scan_ticket {
    enum class phase { prefetching, demand, covered };
    phase owner{phase::prefetching};
    bool demand_started{false};
    shared_scan_budget::token shared;
  };
  using split_key = std::weak_ptr<const op::scan::scan_info>;

  void on_prefetch_complete(split_key const& split,
                            std::shared_ptr<scan_ticket> const& ticket,
                            op::scan::scan_info::prefetch_outcome out);
  /// Release capacity, or transfer it to an overlapping demand read if prefetch
  /// failed/was abandoned. Called only after preparation/IO has settled.
  void settle_prefetch(split_key const& split,
                       std::shared_ptr<scan_ticket> const& ticket,
                       bool covered);

  void arm_prefetching();

  /// What charging a split against the memory bound found.
  enum class staging_charge : std::uint8_t {
    charged,      ///< within the bound (or the split names no cache chunks)
    over_budget,  ///< no room yet; nothing was charged
    disposed,     ///< the consumer is already done with the split
  };
  /// Charge @p task's staging bytes against the memory bound, before its
  /// buffers are attached.  A split the readahead already charged stays charged.
  /// May throw @c std::bad_alloc; nothing is charged then.
  [[nodiscard]] staging_charge charge_staging(std::shared_ptr<op::scan::scan_info> const& task);
  /// Give a split's charge back: it was disposed, or its attempt ended without
  /// attaching a buffer.  A no-op for a split that holds none.
  void refund_staging(split_key const& split);
  /// @ref refund_staging for a caller that already holds @ref _tickets_mutex.
  void refund_staging_locked(split_key const& split);

  /// One arena's worth of claimed HOST memory: the lease on the cache arena that
  /// requests for @c device stage into, and the staging bytes charged against it.
  struct claim_key {
    cucascade::io::cache::fs_cache const* cache;  ///< identity only, never dereferenced
    int device;                                   ///< -1 when the split named none
    auto operator<=>(claim_key const&) const = default;
  };
  struct staging_claim {
    cucascade::io::cache::staging_lease lease;
    std::size_t charged{0};
    /// Not yet seen by @ref grow_claims, which is where a byte bound is claimed whole.
    bool fresh{true};
  };
  /// Grow the leases to cover what is charged (and a byte bound up front).  Calls
  /// into the HOST resource, so it runs on the worker without @ref _tickets_mutex.
  void grow_claims();
  /// Shrink every lease to what is still charged against it.
  void shrink_claims_locked() noexcept;

  /// This query's readahead outcomes; see @ref readahead_counters.
  readahead_counters _counters;
  std::shared_ptr<op::scan::physical_check_counters> _physical_counters;
  uint64_t _query_token = 0;

  std::stop_source _stop_source;
  std::jthread _prefetch_worker;

  struct prefetch_work_queue {
    std::mutex _mutex;
    std::size_t operator_id{0};
    std::deque<std::weak_ptr<op::scan::scan_info>> _queue;
    bool is_finished{false};

    void close()
    {
      std::lock_guard lock{_mutex};
      is_finished = true;
    }

    void push(const std::shared_ptr<op::scan::scan_info>& task)
    {
      std::lock_guard lock{_mutex};
      if (!is_finished) { _queue.push_back(task); }
    }

    /// The next split worth prefetching from this operator.  Never blocks: the
    /// three answers are what the caller needs to tell apart, and only it knows
    /// what to do about the third.
    ///
    ///   - a task              : prefetch this one
    ///   - engaged, but null   : this operator is finished -- drained AND its
    ///                           producer closed, so it can never emit again and
    ///                           the caller should move past it for good
    ///   - @c std::nullopt     : nothing right now, but the producer is still
    ///                           open; ask again after a push or a close
    std::optional<std::shared_ptr<op::scan::scan_info>> get_next_candidate(
      readahead_counters& counters)
    {
      std::lock_guard lock{_mutex};
      while (!_queue.empty()) {
        // Two reasons to drop an entry without handing it out: its split is gone
        // (nothing left to prefetch), or the consumer already reached it, so a
        // prefetch would only duplicate the read the executor is doing.  Neither
        // can recover -- a split does not come back and scan stages only advance
        // -- so both are discarded rather than left to block the head.
        auto task = _queue.front().lock();
        if (!task) {
          counters.dropped_expired.fetch_add(1, std::memory_order_relaxed);
          _queue.pop_front();
          continue;
        }
        if (task->has_fallen_behind()) {
          counters.dropped_fell_behind.fetch_add(1, std::memory_order_relaxed);
          _queue.pop_front();
          continue;
        }
        // Viable: this is the candidate, and popping it is the hand-off.
        _queue.pop_front();
        return task;
      }
      // Empty.  Which kind of empty is the whole question: closed means never
      // again, open means not yet.
      if (is_finished) { return std::shared_ptr<op::scan::scan_info>{}; }
      return std::nullopt;
    }
  };

  std::unordered_map<size_t, size_t> _operator_id_to_queue_index;
  std::vector<std::unique_ptr<prefetch_work_queue>> _ordered_work_queues;
  /// Scan IOs worth keeping in flight; 0 means the backend opted out.  Declared
  /// ahead of the gatekeeper because it initialises it.
  std::size_t _budget{0};
  /// Built with the manager, so it is reachable the moment this is subscribed
  /// for stage events -- which happens before @ref start runs.  It hands out no
  /// tickets until armed, so existing this early costs nothing.
  gatekeeper _gatekeeper;
  query_id_t _query_id{make_query_id(0)};
  std::shared_ptr<shared_scan_budget> _shared_budget;
  std::optional<std::size_t> _budget_override;
  std::mutex _tickets_mutex;
  // Ownership identity avoids confusing a late completion with a new split
  // allocated at the same address. Neither the map nor callbacks retain splits.
  std::map<split_key, std::shared_ptr<scan_ticket>, std::owner_less<>> _tickets;
  /// What the staged splits below may add up to.
  readahead_memory_bound _memory_bound;
  /// Staging bytes charged to each split that still holds them, and their sum.
  /// Guarded by @ref _tickets_mutex.
  struct staged_split {
    std::size_t bytes{0};
    /// What the split charged to each claim, to take back on refund.
    std::vector<std::pair<claim_key, std::size_t>> claims;
  };
  std::map<split_key, staged_split, std::owner_less<>> _staged;
  std::size_t _staged_bytes{0};
  /// Claims by cache and device.  Taken after @ref _tickets_mutex when both are
  /// held; @ref grow_claims takes it alone.
  std::mutex _claims_mutex;
  std::map<claim_key, staging_claim> _claims;
  /// The worker is done reading ahead: claims now only shrink.  Under @ref _claims_mutex.
  bool _claims_draining{false};
  shared_scan_budget::token acquire_shared_ticket(const op::scan::scan_info& task, bool demand);
  std::atomic<bool> _prefetching_started{false};
  std::atomic<size_t> _cursor{0};

  /// Fill speculative capacity; abandon a candidate after bounded eviction attempts.
  void worker_loop(const std::stop_token& st);

  prefetch_strategy _strategy{prefetch_strategy::eager};
};

}  // namespace sirius::scan_manager
